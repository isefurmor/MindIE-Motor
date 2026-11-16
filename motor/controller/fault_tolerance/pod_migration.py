# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#         http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Decision layer for faulty-Pod data migration.

Pure logic only: no HTTP, no k8s, no threads. The strategy
(``strategy/pod_migration.py``) owns the IO orchestration, this module only
answers two questions:

1. Is this pod-level hardware fault one that a restart can never heal, and is
   it therefore worth migrating off?  (:class:`RestartabilityResolver`)
2. If so, which surviving pod should receive the ranks, and may we try at all?
   (:class:`PodMigrationPlanner`)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from collections.abc import Callable
from enum import Enum
from typing import Any

from motor.common.logger import get_logger
from motor.common.resources import InsStatus
from motor.common.resources.endpoint import EndpointStatus
from motor.controller.fault_tolerance.dp_scale_down import ScaleDownContext, TopologyResolver
from motor.controller.fault_tolerance.fault_types import (
    A2_PD_ISOLATION_FAULT_CODES,
    FaultLevel,
    instance_requires_a2_linkdown_l6,
    is_800i_a2,
)


logger = get_logger(__name__)


class Restartability(str, Enum):
    """Whether a restart could plausibly heal the observed fault."""

    RESTARTABLE = "RESTARTABLE"
    NOT_RESTARTABLE_LOCAL = "NOT_RESTARTABLE_LOCAL"
    NOT_RESTARTABLE_GLOBAL = "NOT_RESTARTABLE_GLOBAL"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class PodMigrationPlan:
    """One immutable migration decision for a single pod."""

    instance_id: int
    job_name: str
    source_pod: str
    source_ranks: tuple[int, ...]
    target_pod: str
    target_ranks: tuple[int, ...]
    fault_keys: tuple[str, ...]
    fault_type: str
    reason: str

    @property
    def all_ranks(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.source_ranks) | set(self.target_ranks)))


@dataclass(frozen=True)
class PodMigrationContext:
    """Context handed to ``PodMigrationStrategy.bind_context``."""

    plan: PodMigrationPlan
    fallback_strategy: str
    fault_keys: tuple[str, ...]


def gate_ttl_sec(migration_config: Any) -> float:
    """How long the restart gate must stay closed for one migration round.

    Both the FaultManager (before submitting the strategy) and the strategy
    itself (renewal on every poll) use this single value, so the gate can never
    expire in the middle of a step that still needs it closed.
    """
    if migration_config.restart_gate_ttl_sec > 0:
        return float(migration_config.restart_gate_ttl_sec)
    # Degraded hold is part of the rebuild wait, so it must be inside the TTL;
    # otherwise the gate silently expires mid-hold and the partial-loss
    # shutdown kills the very pods we are protecting.
    return float(
        migration_config.migration_timeout_sec
        + migration_config.recycle_wait_timeout_sec
        + migration_config.rebuild_wait_timeout_sec
        + migration_config.degraded_hold_sec
        + 60
    )


class RestartabilityResolver:
    """Classify a fault as restartable / local / global using existing evidence only."""

    @staticmethod
    def classify(
        context: ScaleDownContext,
        node_ready: bool | None,
        fault_level: FaultLevel = FaultLevel.HEALTHY,
    ) -> Restartability:
        """Return the restart verdict for one instance's current evidence.

        ``node_ready`` is the readiness of the node hosting the faulty pod:
        ``True`` = Ready, ``False`` = NotReady, ``None`` = unknown.
        """
        if not (context.hardware_fault_observed or context.engine_fault_observed):
            # Pure software evidence (or nothing at all): the legacy restart
            # ladder is still the right answer.
            if fault_level <= FaultLevel.L3:
                return Restartability.RESTARTABLE
            return Restartability.RESTARTABLE if not context.hardware_fault_observed else Restartability.UNKNOWN
        if context.hardware_fault_observed and not context.hardware_mapping_complete:
            # Cannot even tell which pod owns the fault; never migrate blind.
            return Restartability.NOT_RESTARTABLE_GLOBAL
        if node_ready is False:
            # The node itself is gone: the source data is unreadable and the pod
            # name is not released, so a same-ordinal rebuild cannot even start.
            return Restartability.NOT_RESTARTABLE_GLOBAL
        if node_ready is None:
            return Restartability.UNKNOWN
        return Restartability.NOT_RESTARTABLE_LOCAL


class PodMigrationPlanner:
    """Decide whether one pod-level hardware fault should be migrated off."""

    @staticmethod
    def _a2_pd_isolation_excluded(instance: Any, config: Any) -> bool:
        """A2 PD linkdown must keep tearing the whole instance down (L6 -> NmSuicide)."""
        try:
            hardware_type = config.hardware_type  # type: ignore[attr-defined]
        except AttributeError:
            hardware_type = getattr(config.fault_tolerance_config, "hardware_type", "")
        if not is_800i_a2(hardware_type):
            return False
        if not instance_requires_a2_linkdown_l6(instance):
            return False
        return bool(A2_PD_ISOLATION_FAULT_CODES)

    @staticmethod
    def plan(
        instance: Any,
        context: ScaleDownContext,
        config: Any,
        runtime: dict[str, Any] | None = None,
        node_ready_lookup: Callable[[str], bool | None] | None = None,
        delete_channel_available: bool = True,
        fault_type: str = "npu-hardware-fault",
    ) -> PodMigrationPlan | None:
        """Return a migration plan, or None when this fault must use the legacy path.

        Every rejection is fail-closed and logged at debug level with a stable
        reason string, so a missing migration can always be explained from logs.
        """
        migration_config = config.fault_tolerance_config.pod_migration_config
        if not migration_config.enable_pod_migration:
            return PodMigrationPlanner._reject(instance, "disabled")

        # A2 PD isolation is deliberately excluded BEFORE anything else: that
        # path raises the fault to L6 and hands it to NmSuicideStrategy so the
        # whole instance exits together. Migrating would break the isolation.
        if PodMigrationPlanner._a2_pd_isolation_excluded(instance, config):
            return PodMigrationPlanner._reject(instance, "a2_pd_isolation")

        if instance is None or getattr(instance, "status", None) != InsStatus.ACTIVE:
            return PodMigrationPlanner._reject(instance, "instance_not_active")
        if not context.hardware_fault_observed:
            return PodMigrationPlanner._reject(instance, "no_hardware_evidence")
        if not context.hardware_mapping_complete:
            return PodMigrationPlanner._reject(instance, "hardware_mapping_incomplete")
        if not context.hardware_affected_ranks:
            return PodMigrationPlanner._reject(instance, "no_affected_ranks")
        if migration_config.require_engine_evidence and not context.engine_fault_observed:
            return PodMigrationPlanner._reject(instance, "engine_evidence_required")
        if not delete_channel_available:
            # Without the annotation channel the pod can be stopped but never
            # removed, which turns "migrate + rebuild" into "migrate + restart
            # in place" — the exact failure mode this feature exists to avoid.
            return PodMigrationPlanner._reject(instance, "delete_channel_unavailable")

        try:
            pod_ranks = TopologyResolver.pod_dp_ranks(instance)
        except ValueError as error:
            logger.debug("Instance %s: pod rank topology unavailable: %s", PodMigrationPlanner._ins(instance), error)
            return PodMigrationPlanner._reject(instance, "topology_unavailable")

        affected = set(context.hardware_affected_ranks)
        hit_pods = {pod_ip: ranks for pod_ip, ranks in pod_ranks.items() if ranks & affected}
        if len(hit_pods) != 1:
            # One pod at a time. Multiple faulty pods are a job-level problem
            # and belong to the existing scale-down / reconfiguration paths.
            return PodMigrationPlanner._reject(instance, "multiple_pods_affected" if hit_pods else "no_pod_hit")

        source_pod, source_ranks = next(iter(hit_pods.items()))
        if not source_ranks <= affected:
            return PodMigrationPlanner._reject(instance, "partial_pod_coverage")
        if migration_config.require_local_fault:
            # Only pod-level faults on a Ready node: a NotReady node loses the
            # source data and keeps the pod name, so a same-ordinal rebuild
            # cannot even be requested.
            node_ready = node_ready_lookup(source_pod) if node_ready_lookup is not None else None
            if node_ready is False:
                return PodMigrationPlanner._reject(instance, "node_not_ready")
            if node_ready is None:
                return PodMigrationPlanner._reject(instance, "node_status_unknown")

        survivors = {pod_ip: ranks for pod_ip, ranks in pod_ranks.items() if pod_ip != source_pod}
        if not survivors:
            return PodMigrationPlanner._reject(instance, "no_surviving_pod")

        if runtime is not None:
            attempts = PodMigrationPlanner._attempts_in_window(runtime, migration_config.attempt_window_sec)
            if attempts >= migration_config.max_migration_attempts:
                logger.error(
                    "Instance %s: pod migration attempts exhausted (%d in %ss), staying degraded",
                    PodMigrationPlanner._ins(instance),
                    attempts,
                    migration_config.attempt_window_sec,
                )
                return PodMigrationPlanner._reject(instance, "attempts_exhausted")

        target_pod = PodMigrationPlanner.select_target(
            instance,
            excluded={source_pod},
            mode=migration_config.target_selection,
            explicit_ip=migration_config.target_pod_ip,
        )
        if target_pod is None:
            return PodMigrationPlanner._reject(instance, "no_valid_target")

        return PodMigrationPlan(
            instance_id=int(getattr(instance, "id", 0)),
            job_name=str(getattr(instance, "job_name", "")),
            source_pod=source_pod,
            source_ranks=tuple(sorted(source_ranks)),
            target_pod=target_pod,
            target_ranks=tuple(sorted(survivors.get(target_pod, set()))),
            fault_keys=tuple(context.fault_keys),
            fault_type=fault_type,
            reason="whole_pod_hardware_fault",
        )

    @staticmethod
    def select_target(instance: Any, excluded: set[str], mode: str, explicit_ip: str) -> str | None:
        """Pick the surviving pod that should absorb the migrated ranks."""
        candidates = PodMigrationPlanner._eligible_targets(instance, excluded)
        if not candidates:
            return None
        if mode == "explicit":
            return explicit_ip if explicit_ip in candidates else None
        # least_workload: the pod already carrying the least compute load.
        def score(pod_ip: str) -> tuple[float, str]:
            return (candidates[pod_ip]["score"], pod_ip)

        return min(candidates, key=score)

    @staticmethod
    def _eligible_targets(instance: Any, excluded: set[str]) -> dict[str, dict[str, Any]]:
        endpoints = getattr(instance, "endpoints", None)
        if not isinstance(endpoints, dict):
            return {}
        original = getattr(instance, "original_dp_ranks", None)
        original_ranks = {int(rank) for rank in original} if isinstance(original, (list, tuple, set)) else set()
        if not original_ranks:
            try:
                original_ranks = set(TopologyResolver.original_dp_ranks(instance))
            except ValueError:
                return {}
        candidates: dict[str, dict[str, Any]] = {}
        for pod_ip, pod_endpoints in endpoints.items():
            if not isinstance(pod_ip, str) or not isinstance(pod_endpoints, dict):
                continue
            if pod_ip in excluded:
                continue
            routable = [
                endpoint
                for endpoint in pod_endpoints.values()
                if not getattr(endpoint, "headless", False) and int(endpoint.id) in original_ranks
            ]
            if not routable:
                # Headless-only pods cannot serve external traffic.
                continue
            if any(endpoint.status != EndpointStatus.NORMAL for endpoint in routable):
                continue
            candidates[pod_ip] = {
                "score": sum(endpoint.workload.calculate_workload_score() for endpoint in routable),
                "ranks": {int(endpoint.id) for endpoint in routable},
            }
        return candidates

    @staticmethod
    def _attempts_in_window(runtime: dict[str, Any], window_sec: int) -> int:
        attempts = runtime.get("migration_attempts") or {}
        if not isinstance(attempts, dict):
            return 0
        now = time.time()
        count = 0
        for dispatched_at in attempts.values():
            if isinstance(dispatched_at, bool) or not isinstance(dispatched_at, (int, float)):
                continue
            if now - float(dispatched_at) <= window_sec:
                count += 1
        return count

    @staticmethod
    def _ins(instance: Any) -> int:
        return int(getattr(instance, "id", 0)) if instance is not None else 0

    @staticmethod
    def _reject(instance: Any, reason: str) -> None:
        logger.debug("Instance %s: pod migration not planned (%s)", PodMigrationPlanner._ins(instance), reason)
        return None
