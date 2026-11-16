# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#         http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Orchestrate one faulty-Pod data migration and same-ordinal rebuild.

Sequence (S0..S5 in the design doc):

    S0  gate closed, rank withdrawn from the Coordinator view
    S1  POST /node-manager/migration on the faulty pod's own NodeManager
    S2  poll until SUCCEEDED (never stop the source before that)
    S3  stop the source NodeManager, clear it from the roster
    S3.5 annotate pod-status:Unhealthy-* so infer-operator deletes the pod
    S4  wait for the rebuilt Pod to register and refill the same rank
    S5  SET the full roster, back to NORMAL, gate released

Every failure path releases the gate *before* submitting the fallback: a
fallback blocked by our own gate is a livelock (invariant I9).
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from motor.common.logger import get_logger
from motor.common.resources.endpoint import EndpointStatus
from motor.common.resources.instance import DEFAULT_ACTIVE_HEARTBEAT_TIMEOUT
from motor.controller.api_client.migration_api_client import (
    MigrationApiClient,
    MigrationClientError,
    MigrationHandle,
    MigrationRequest,
    MigrationState,
)
from motor.controller.fault_tolerance.dp_scale_down import (
    FtPhase,
    TopologyResolver,
    get_ft_runtime_store,
)
from motor.controller.fault_tolerance.pod_lifecycle import PodLifecycle
from motor.controller.fault_tolerance.pod_migration import (
    PodMigrationContext,
    PodMigrationPlan,
    gate_ttl_sec,
)
from motor.controller.fault_tolerance.pod_recycle import PodRecycle
from motor.controller.fault_tolerance.restart_gate import RestartGate
from motor.controller.fault_tolerance.serving_overlay import ServingOverlay
from motor.controller.fault_tolerance.strategy.base import StrategyBase


logger = get_logger(__name__)


class PodMigrationStrategy(StrategyBase):
    """Migrate a faulty Pod's data away, then rebuild it under the same ordinal."""

    #: Used when the rebuilt Pod has not appeared yet: keep serving on N-1 ranks.
    DEGRADED_WARNING = "pod migration: rebuilt pod not registered yet, serving degraded"

    def __init__(self) -> None:
        super().__init__()
        self._instance_id = 0
        self._plan: PodMigrationPlan | None = None
        self._handle: MigrationHandle | None = None
        self._degraded = False

    # ------------------------------------------------------------------ helpers

    @property
    def _migration_config(self) -> Any:
        if self._controller_config is None:
            raise RuntimeError("strategy configuration is not bound")
        return self._controller_config.fault_tolerance_config.pod_migration_config

    def _context(self) -> PodMigrationContext:
        context = self.strategy_context
        if not isinstance(context, PodMigrationContext):
            raise RuntimeError("PodMigrationStrategy requires a PodMigrationContext")
        return context

    def _gate_ttl(self) -> float:
        return gate_ttl_sec(self._migration_config)

    def _renew_gate(self) -> None:
        """Re-apply the gate every poll: TTL expiry must never go unnoticed."""
        plan = self._plan
        if plan is None:
            return
        if not RestartGate.is_blocked(self._instance_id, plan.source_pod):
            logger.warning(
                "Instance %d: restart gate lost for pod %s during migration, re-applying",
                self._instance_id,
                plan.source_pod,
            )
            RestartGate.block_pod(self._instance_id, plan.source_pod, reason="pod_migration", ttl_sec=self._gate_ttl())
        RestartGate.suppress_partial_loss(self._instance_id, ttl_sec=self._gate_ttl())

    def _get_instance(self) -> Any:
        from motor.controller.core.instance_manager import InstanceManager

        return InstanceManager().get_instance(self._instance_id)

    @staticmethod
    def _k8s_client() -> Any:
        from motor.controller.fault_tolerance.fault_manager import FaultManager

        return getattr(FaultManager(), "k8s_client", None)

    def _node_manager_for(self, instance: Any, pod_ip: str) -> Any:
        for node_mgr in instance.get_node_managers():
            if node_mgr.pod_ip == pod_ip:
                return node_mgr
        return None

    # ------------------------------------------------------------------ lifecycle

    def execute(self, instance_id: int) -> None:
        self._instance_id = instance_id
        try:
            context = self._context()
            self._plan = context.plan
            self._run(context.plan)
        except Exception as error:  # noqa: BLE001 - always converge
            logger.exception("Instance %d: pod migration crashed", instance_id)
            self._fail("pod migration crashed: %s" % error)

    def stop(self) -> None:
        """Interrupted by an upgrade/preemption: cancel the task and release the gate."""
        self.event.set()
        if self._handle is not None and not self._handle.is_terminal and self._plan is not None:
            instance = self._get_instance()
            node_mgr = self._node_manager_for(instance, self._plan.source_pod) if instance is not None else None
            if node_mgr is not None:
                MigrationApiClient.cancel(node_mgr, self._handle.migration_id, self._request_timeout())
        RestartGate.clear(self._instance_id)

    def _request_timeout(self) -> float:
        return float(self._migration_config.request_timeout_sec)

    # ------------------------------------------------------------------ steps

    def _run(self, plan: PodMigrationPlan) -> None:
        store = get_ft_runtime_store()
        instance_id = self._instance_id
        instance = self._get_instance()
        if instance is None:
            logger.error("Instance %d: pod migration aborted, instance is gone", instance_id)
            return

        # S0: gate + rank withdrawal. The FaultManager already closed the gate
        # before submitting; re-applying here refreshes the TTL and covers the
        # window between planning and this thread actually starting.
        RestartGate.block_pod(instance_id, plan.source_pod, reason="pod_migration", ttl_sec=self._gate_ttl())
        RestartGate.suppress_partial_loss(instance_id, ttl_sec=self._gate_ttl())
        store.transition(
            instance_id,
            phase=FtPhase.MIGRATING,
            pending_removed_ranks=list(plan.source_ranks),
            migration_source_pod=plan.source_pod,
            migration_target_pod=plan.target_pod,
            migration_started_at=time.time(),
            migration_id="",
            migration_mode="",
            degraded=False,
            last_error=None,
        )
        store.bump_migration_attempt(instance_id, plan.source_ranks[0])
        if not ServingOverlay.publish(instance):
            self._fail("survivor publication failed")
            return
        store.transition(instance_id, serving_published=True)

        # S1: dispatch. The migration endpoint lives on the faulty pod's own
        # NodeManager: the data is on the source side and, for a pod-level
        # hardware fault, the node is still Ready so that NodeManager answers.
        node_mgr = self._node_manager_for(instance, plan.source_pod)
        if node_mgr is None:
            self._fail("source node manager missing")
            return
        request = MigrationRequest(
            request_id=str(uuid.uuid4()),
            instance_id=instance_id,
            job_name=plan.job_name,
            source_pod_ip=plan.source_pod,
            source_dp_ranks=plan.source_ranks,
            target_pod_ip=plan.target_pod,
            target_dp_ranks=plan.target_ranks,
            timeout_sec=float(self._migration_config.migration_timeout_sec),
        )
        try:
            handle = MigrationApiClient.create(
                node_mgr,
                request,
                self._request_timeout(),
                max_attempts=self._migration_config.max_attempts,
            )
        except Exception as error:  # noqa: BLE001 - any dispatch failure fails over
            self._fail("migration create failed: %s" % error)
            return
        self._handle = handle
        store.transition(instance_id, migration_id=handle.migration_id, migration_mode=handle.mode)
        if handle.mode == "stub":
            logger.warning(
                "Instance %d: migration served by the NodeManager stub (5s, no data moved), ranks=%s",
                instance_id,
                list(plan.source_ranks),
            )

        # S2: wait. Nothing may stop the source before SUCCEEDED (invariant I1/I8).
        state = self._await_migration(node_mgr)
        if state is not MigrationState.SUCCEEDED:
            MigrationApiClient.cancel(node_mgr, handle.migration_id, self._request_timeout())
            self._fail("migration %s" % (state.value if state is not None else "timeout"))
            return

        # S3: recycle the source. Unblock the pod (S3 must be able to stop it)
        # but keep the instance-level suppression (C2 would kill the survivors).
        RestartGate.unblock_pod(instance_id, plan.source_pod)
        store.transition(instance_id, phase=FtPhase.RECYCLING_POD)
        instance = self._get_instance()
        if instance is None:
            logger.error("Instance %d: gone before recycle, nothing to do", instance_id)
            return
        PodLifecycle.stop_recyclable_pods(instance, [plan.source_pod])
        if self._pod_still_in_roster(instance, plan.source_pod):
            self._fail("recycle failed: pod still in roster")
            return

        # S3.5: make the pod actually disappear (stop only restarts the container).
        k8s_client = self._k8s_client()
        if not PodRecycle.mark_unhealthy(k8s_client, plan.source_pod, plan.fault_type):
            self._fail("pod delete channel unavailable")
            return
        if not PodRecycle.wait_gone(k8s_client, plan.source_pod, self._migration_config.pod_delete_timeout_sec):
            self._fail("pod delete timeout (Terminating?)")
            return

        # S4: wait for the same-ordinal rebuild to refill the rank slot.
        store.transition(instance_id, phase=FtPhase.WAITING_REBUILD)
        if not self._await_rebuild(plan):
            self._fail("rebuild timeout")
            return

        # S5: publish the full roster and return to normal.
        instance = self._get_instance()
        if instance is None:
            logger.error("Instance %d: gone before final publication", instance_id)
            return
        if not ServingOverlay.publish_full_roster(instance):
            store.transition(instance_id, last_error="ServingOverlay publication pending")
            self._fail("publication failed")
            return
        store.transition(
            instance_id,
            phase=FtPhase.NORMAL,
            pending_removed_ranks=[],
            migration_id="",
            migration_started_at=None,
            migration_mode="",
            degraded=False,
            serving_published=True,
            last_error=None,
        )
        RestartGate.clear(instance_id)
        logger.warning(
            "Instance %d: pod migration finished, rank(s) %s restored on %s",
            instance_id,
            list(plan.source_ranks),
            plan.target_pod,
        )

    # ------------------------------------------------------------------ waits

    def _await_migration(self, node_mgr: Any) -> MigrationState | None:
        """Poll until terminal. Returns None on timeout or interruption."""
        handle = self._handle
        if handle is None:
            return None
        config = self._migration_config
        deadline = time.time() + float(config.migration_timeout_sec)
        poll = float(config.poll_interval_sec)
        while not self.event.is_set():
            self._renew_gate()
            if handle.state.is_terminal:
                return handle.state
            try:
                handle = MigrationApiClient.query(node_mgr, handle.migration_id, self._request_timeout())
            except Exception as error:  # noqa: BLE001 - a flaky poll must not kill the budget
                logger.warning(
                    "Instance %d: migration poll failed (will retry until deadline): %s",
                    self._instance_id,
                    error,
                )
            else:
                self._handle = handle
                logger.debug(
                    "Instance %d: migration %s -> %s",
                    self._instance_id,
                    handle.migration_id,
                    handle.state.value,
                )
                if handle.state.is_terminal:
                    return handle.state
            if time.time() >= deadline:
                logger.error("Instance %d: migration %s timed out", self._instance_id, handle.migration_id)
                return None
            if self.event.wait(poll):
                return None
        return None

    def _await_rebuild(self, plan: PodMigrationPlan) -> bool:
        """Wait for the rebuilt pod to refill the ranks, with a degraded hold."""
        config = self._migration_config
        runtime = get_ft_runtime_store().get(self._instance_id) or {}
        wanted = [int(rank) for rank in runtime.get("original_dp_ranks") or []]
        if not wanted:
            wanted = list(plan.all_ranks)
        deadline = time.time() + float(config.rebuild_wait_timeout_sec)
        poll = float(config.poll_interval_sec)
        degraded_deadline: float | None = None
        while not self.event.is_set():
            self._renew_gate()
            instance = self._get_instance()
            if instance is None:
                logger.error("Instance %d: gone while waiting for the rebuilt pod", self._instance_id)
                return False
            ok, missing, not_normal = TopologyResolver.roster_ranks_present(instance, wanted)
            if ok:
                self._check_ordinal(plan)
                logger.info(
                    "Instance %d: rebuilt pod refilled ranks %s (not_normal=%s)",
                    self._instance_id,
                    wanted,
                    not_normal,
                )
                return True
            survivor_fault = self._survivor_fault(instance, set(wanted) - set(plan.source_ranks))
            if survivor_fault:
                logger.error("Instance %d: migration aborted, %s", self._instance_id, survivor_fault)
                return False
            now = time.time()
            if degraded_deadline is None and now >= deadline:
                if config.degraded_hold_sec <= 0:
                    logger.error("Instance %d: rebuild timeout, ranks missing %s", self._instance_id, missing)
                    return False
                # Keep serving on the survivors instead of tearing the instance
                # down: a Pending rebuild often clears once resources free up.
                degraded_deadline = now + float(config.degraded_hold_sec)
                self._degraded = True
                get_ft_runtime_store().transition(self._instance_id, degraded=True)
                logger.error(
                    "Instance %d: %s (missing=%s), holding %ss before failing over",
                    self._instance_id,
                    self.DEGRADED_WARNING,
                    missing,
                    config.degraded_hold_sec,
                )
            elif degraded_deadline is not None and now >= degraded_deadline:
                logger.error(
                    "Instance %d: rebuild still pending after degraded hold, ranks missing %s",
                    self._instance_id,
                    missing,
                )
                return False
            if self.event.wait(poll):
                return False
        return False

    def _pod_still_in_roster(self, instance: Any, pod_ip: str) -> bool:
        registered = {node_mgr.pod_ip for node_mgr in instance.get_node_managers()}
        return pod_ip in registered or pod_ip in getattr(instance, "endpoints", {})

    def _survivor_fault(self, instance: Any, survivor_ranks: set[int]) -> str | None:
        """Reason to abort when a surviving pod dropped out during the wait."""
        if not survivor_ranks:
            return None
        registered = {node_mgr.pod_ip for node_mgr in instance.get_node_managers()}
        by_rank: dict[int, Any] = {}
        for endpoint in TopologyResolver.iter_raw_endpoints(instance):
            if getattr(endpoint, "headless", False):
                continue
            by_rank[int(endpoint.id)] = endpoint
        now = time.time()
        for rank in sorted(survivor_ranks):
            endpoint = by_rank.get(rank)
            if endpoint is None or endpoint.ip not in registered:
                return "survivor rank %s node manager gone" % rank
            if endpoint.status == EndpointStatus.ABNORMAL:
                return "survivor rank %s endpoint abnormal" % rank
            if endpoint.hb_timestamp > 0 and not endpoint.is_alive(now, DEFAULT_ACTIVE_HEARTBEAT_TIMEOUT):
                return "survivor rank %s heartbeat timeout" % rank
        return None

    def _check_ordinal(self, plan: PodMigrationPlan) -> None:
        """Best-effort observation that the rebuilt pod kept its ordinal."""
        k8s_client = self._k8s_client()
        if k8s_client is None or not getattr(k8s_client, "get_pod_name_by_pod_ip", None):
            return
        try:
            from motor.controller.fault_tolerance.pod_recycle import pod_namespace

            name = k8s_client.get_pod_name_by_pod_ip(plan.source_pod, pod_namespace())
        except Exception as error:  # noqa: BLE001 - observation only
            logger.debug("Instance %d: ordinal check skipped: %s", self._instance_id, error)
            return
        if not name:
            return
        ordinal = name.rsplit("-", 1)[-1]
        expected = plan.source_ranks[0]
        if ordinal.isdigit() and int(ordinal) != expected:
            logger.warning(
                "Instance %d: rebuilt pod %s ordinal does not match rank slot %s",
                self._instance_id,
                name,
                expected,
            )

    # ------------------------------------------------------------------ failure

    def _fail(self, reason: str) -> None:
        """Release the gate first, then fail over (order is invariant I9)."""
        instance_id = self._instance_id
        RestartGate.clear(instance_id)
        try:
            get_ft_runtime_store().transition(
                instance_id,
                phase=FtPhase.RECONFIGURING,
                degraded=False,
                last_error=reason,
            )
        except Exception as error:  # noqa: BLE001 - never strand the strategy slot
            logger.error("Instance %d: cannot record migration failure: %s", instance_id, error)
        logger.error("Instance %d: pod migration failed: %s", instance_id, reason)
        self.mark_failed()
        # StrategyBase.mark_failed() only sets _is_failed; without this the slot
        # is never recycled and the instance stays in RECONFIGURING forever.
        with self._lock:
            self._is_finished = True
