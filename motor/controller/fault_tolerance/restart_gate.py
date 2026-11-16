# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#         http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Per-pod restart veto and per-instance partial-loss suppression.

The Controller can only "not restart" a faulty pod by not telling its
NodeManager to stop: kubelet restarts every container of a live Pod
unconditionally (restartPolicy=Always), so there is no cluster-side switch to
hold. This gate is therefore the single mechanism behind "give up restarting"
and every restart channel must consult it before dispatching:

- C1 whole-instance reconfiguration  -> filter stopped pods
- C2 partial-loss shutdown           -> suppress the whole channel
- C3/C4 engine relaunch              -> skip the pod without escalating
- C5 NodeManager suicide             -> abandon the whole strategy

It holds in-memory state only. Losing it on a Controller restart is the
intended semantics: the interrupted migration phase is failed over to the
legacy fallback at the same time, so a stale gate can never strand an instance.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from motor.common.logger import get_logger


logger = get_logger(__name__)


@dataclass(frozen=True)
class _BlockEntry:
    """One pod-level veto with an expiry so a lost strategy cannot strand it."""

    reason: str
    deadline: float


class RestartGate:
    """Thread-safe registry of pods that must not be stopped or restarted."""

    _blocked: dict[int, dict[str, _BlockEntry]] = {}
    _suppressed: dict[int, float] = {}
    _lock = threading.RLock()

    @classmethod
    def block_pod(cls, instance_id: int, pod_ip: str, reason: str, ttl_sec: float) -> None:
        """Veto every stop/restart dispatch targeting ``pod_ip``."""
        if not pod_ip:
            return
        deadline = time.time() + max(float(ttl_sec), 0.0)
        with cls._lock:
            entries = cls._blocked.setdefault(instance_id, {})
            previous = entries.get(pod_ip)
            entries[pod_ip] = _BlockEntry(reason=reason, deadline=deadline)
        if previous is None:
            logger.warning(
                "Instance %d: restart gate CLOSED for pod %s (reason=%s, ttl=%ss)",
                instance_id,
                pod_ip,
                reason,
                ttl_sec,
            )

    @classmethod
    def unblock_pod(cls, instance_id: int, pod_ip: str) -> None:
        """Release one pod-level veto (e.g. when its migration succeeded)."""
        with cls._lock:
            entries = cls._blocked.get(instance_id)
            if not entries or pod_ip not in entries:
                return
            entries.pop(pod_ip, None)
            if not entries:
                cls._blocked.pop(instance_id, None)
        logger.warning("Instance %d: restart gate OPEN for pod %s", instance_id, pod_ip)

    @classmethod
    def is_blocked(cls, instance_id: int, pod_ip: str) -> bool:
        """True while ``pod_ip`` must not be stopped. Expired entries release themselves."""
        now = time.time()
        with cls._lock:
            entries = cls._blocked.get(instance_id)
            if not entries:
                return False
            entry = entries.get(pod_ip)
            if entry is None:
                return False
            if entry.deadline <= now:
                entries.pop(pod_ip, None)
                if not entries:
                    cls._blocked.pop(instance_id, None)
                expired = True
            else:
                expired = False
        if expired:
            logger.warning(
                "Instance %d: restart gate expired for pod %s (reason=%s)",
                instance_id,
                pod_ip,
                entry.reason,
            )
            return False
        return True

    @classmethod
    def blocked_pods(cls, instance_id: int) -> list[str]:
        """Return the pods currently vetoed for one instance."""
        now = time.time()
        with cls._lock:
            entries = cls._blocked.get(instance_id) or {}
            return sorted(pod_ip for pod_ip, entry in entries.items() if entry.deadline > now)

    @classmethod
    def suppress_partial_loss(cls, instance_id: int, ttl_sec: float) -> None:
        """Suppress the whole C2 channel for one transaction."""
        deadline = time.time() + max(float(ttl_sec), 0.0)
        with cls._lock:
            previous = cls._suppressed.get(instance_id)
            cls._suppressed[instance_id] = deadline
        if previous is None:
            logger.warning(
                "Instance %d: partial-loss shutdown SUPPRESSED (ttl=%ss)",
                instance_id,
                ttl_sec,
            )

    @classmethod
    def partial_loss_suppressed(cls, instance_id: int) -> bool:
        """True while C2 must be skipped entirely for this instance."""
        now = time.time()
        with cls._lock:
            deadline = cls._suppressed.get(instance_id)
            if deadline is None:
                return False
            if deadline <= now:
                cls._suppressed.pop(instance_id, None)
                expired = True
            else:
                expired = False
        if expired:
            logger.warning("Instance %d: partial-loss suppression expired", instance_id)
            return False
        return True

    @classmethod
    def clear(cls, instance_id: int) -> None:
        """Drop every veto and suppression for one instance (fallback / NORMAL / delete)."""
        with cls._lock:
            had_block = cls._blocked.pop(instance_id, None)
            had_suppression = cls._suppressed.pop(instance_id, None)
        if had_block or had_suppression is not None:
            logger.warning("Instance %d: restart gate CLEARED", instance_id)

    @classmethod
    def snapshot(cls) -> dict[str, dict]:
        """Expose the current gate state for the fault-tolerance status API."""
        now = time.time()
        with cls._lock:
            return {
                str(instance_id): {
                    "blocked_pods": sorted(
                        pod_ip for pod_ip, entry in entries.items() if entry.deadline > now
                    ),
                    "partial_loss_suppressed": cls._suppressed.get(instance_id, 0.0) > now,
                }
                for instance_id, entries in cls._blocked.items()
            } | {
                str(instance_id): {
                    "blocked_pods": [],
                    "partial_loss_suppressed": deadline > now,
                }
                for instance_id, deadline in cls._suppressed.items()
                if instance_id not in cls._blocked
            }

    @classmethod
    def reset(cls) -> None:
        """Drop all in-memory state (tests and Controller shutdown)."""
        with cls._lock:
            cls._blocked.clear()
            cls._suppressed.clear()
