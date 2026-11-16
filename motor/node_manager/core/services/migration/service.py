# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#         http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""In-memory task registry behind ``/node-manager/migration``.

One NodeManager serves exactly one Pod, so the registry is deliberately
process-local: a task lives as long as the Pod. The Controller keeps the
authoritative decision state (``FtRuntime``) and only uses these endpoints to
dispatch, poll and cancel one migration of *this* Pod's data.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from motor.common.logger import get_logger
from motor.node_manager.core.services.migration.executor import run_migration


logger = get_logger(__name__)

PENDING = "PENDING"
RUNNING = "RUNNING"
SUCCEEDED = "SUCCEEDED"
FAILED = "FAILED"
CANCELLED = "CANCELLED"

TERMINAL_STATES = frozenset({SUCCEEDED, FAILED, CANCELLED})

_ALLOWED_MODES = frozenset({"kv_and_request_state"})

#: Terminal tasks kept for late polls. Bounded so a long-lived Pod cannot grow
#: the registry without limit.
MAX_RETAINED_TASKS = 64


class MigrationRequestError(ValueError):
    """Caller sent a malformed migration request (mapped to HTTP 400)."""


@dataclass
class MigrationTask:
    """One migration of this Pod's DP ranks to another Pod."""

    migration_id: str
    request_id: str
    instance_id: int
    job_name: str
    source_pod_ip: str
    source_dp_ranks: list[int]
    target_pod_ip: str
    target_dp_ranks: list[int]
    timeout_sec: float
    mode: str
    created_at: float
    state: str = PENDING
    detail: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def snapshot(self) -> dict[str, Any]:
        """Wire format of one task (contract 7.1)."""
        return {
            "migration_id": self.migration_id,
            "request_id": self.request_id,
            "state": self.state,
            "detail": self.detail,
            # "stub" until the real data plane lands; informational only.
            "mode": "stub: %s" % self.mode,
            "source": {"pod_ip": self.source_pod_ip, "dp_ranks": list(self.source_dp_ranks)},
            "target": {"pod_ip": self.target_pod_ip, "dp_ranks": list(self.target_dp_ranks)},
        }


def _require_int(value: Any, field_name: str, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise MigrationRequestError("'%s' must be an integer >= %d" % (field_name, minimum))
    return value


def _require_ranks(value: Any, field_name: str) -> list[int]:
    if not isinstance(value, list) or not value:
        raise MigrationRequestError("'%s' must be a non-empty list of DP ranks" % field_name)
    ranks: list[int] = []
    for item in value:
        ranks.append(_require_int(item, field_name, minimum=0))
    return sorted(set(ranks))


def _require_pod(payload: Any, field_name: str) -> tuple[str, list[int]]:
    if not isinstance(payload, dict):
        raise MigrationRequestError("'%s' must be a JSON object" % field_name)
    pod_ip = payload.get("pod_ip")
    if not isinstance(pod_ip, str) or not pod_ip.strip():
        raise MigrationRequestError("'%s.pod_ip' must be a non-empty string" % field_name)
    return pod_ip.strip(), _require_ranks(payload.get("dp_ranks"), "%s.dp_ranks" % field_name)


class MigrationService:
    """Create, track and cancel migration tasks for this Pod."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tasks: dict[str, MigrationTask] = {}
        self._by_request: dict[str, str] = {}
        self._threads: dict[str, threading.Thread] = {}

    # ------------------------------------------------------------------ public

    @classmethod
    def instance(cls) -> "MigrationService":
        """Process-wide singleton (one NodeManager serves one Pod)."""
        return get_migration_service()

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Start one migration task, or return the existing one for this request id.

        ``request_id`` is the Controller's idempotency key: a retried POST must
        not start a second migration of the same ranks.
        """
        task = self._parse(payload)
        with self._lock:
            existing_id = self._by_request.get(task.request_id)
            if existing_id is not None:
                existing = self._tasks.get(existing_id)
                if existing is not None:
                    logger.info(
                        "Migration %s: duplicate request %s, returning existing state %s",
                        existing.migration_id,
                        task.request_id,
                        existing.state,
                    )
                    return existing.snapshot()
            self._tasks[task.migration_id] = task
            self._by_request[task.request_id] = task.migration_id
            self._prune()
        logger.warning(
            "Migration %s accepted: instance=%s job=%s source=%s ranks=%s target=%s ranks=%s timeout=%ss",
            task.migration_id,
            task.instance_id,
            task.job_name,
            task.source_pod_ip,
            task.source_dp_ranks,
            task.target_pod_ip,
            task.target_dp_ranks,
            task.timeout_sec,
        )
        thread = threading.Thread(
            target=self._run,
            args=(task,),
            name="MigrationTask-%s" % task.migration_id,
            daemon=True,
        )
        with self._lock:
            self._threads[task.migration_id] = thread
        thread.start()
        return task.snapshot()

    def get(self, migration_id: str) -> dict[str, Any] | None:
        """Return one task snapshot, or ``None`` when this Pod never saw it."""
        with self._lock:
            task = self._tasks.get(migration_id)
            return task.snapshot() if task is not None else None

    def cancel(self, migration_id: str) -> dict[str, Any] | None:
        """Cancel one task. Terminal tasks keep their final state."""
        with self._lock:
            task = self._tasks.get(migration_id)
            if task is None:
                return None
            if task.state in TERMINAL_STATES:
                logger.info("Migration %s already %s, cancel ignored", migration_id, task.state)
                return task.snapshot()
            task.cancel_event.set()
            # Cancel wins immediately so a poll can never observe SUCCEEDED for
            # a task the Controller already gave up on.
            task.state = CANCELLED
            task.detail = "cancelled by controller"
        logger.warning("Migration %s cancelled", migration_id)
        return task.snapshot()

    def reset(self) -> None:
        """Drop every task (tests / process restart)."""
        with self._lock:
            for task in self._tasks.values():
                task.cancel_event.set()
            self._tasks.clear()
            self._by_request.clear()
            self._threads.clear()

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """Block until every task thread exited. Test helper."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                alive = [thread for thread in self._threads.values() if thread.is_alive()]
            if not alive:
                return True
            alive[0].join(0.05)
        return False

    # ----------------------------------------------------------------- private

    def _parse(self, payload: dict[str, Any]) -> MigrationTask:
        if not isinstance(payload, dict):
            raise MigrationRequestError("body must be a JSON object")
        request_id = payload.get("request_id")
        if not isinstance(request_id, str) or not request_id.strip():
            raise MigrationRequestError("'request_id' must be a non-empty string")
        instance_id = _require_int(payload.get("instance_id"), "instance_id", minimum=0)
        job_name = payload.get("job_name") or ""
        if not isinstance(job_name, str):
            raise MigrationRequestError("'job_name' must be a string")
        source_pod, source_ranks = _require_pod(payload.get("source"), "source")
        target_pod, target_ranks = _require_pod(payload.get("target"), "target")
        if source_pod == target_pod:
            raise MigrationRequestError("'source.pod_ip' and 'target.pod_ip' must differ")
        options = payload.get("options") or {}
        if not isinstance(options, dict):
            raise MigrationRequestError("'options' must be a JSON object")
        timeout_sec = options.get("timeout_sec", 300)
        if not isinstance(timeout_sec, (int, float)) or isinstance(timeout_sec, bool) or timeout_sec <= 0:
            raise MigrationRequestError("'options.timeout_sec' must be a positive number")
        mode = options.get("mode") or "kv_and_request_state"
        if mode not in _ALLOWED_MODES:
            raise MigrationRequestError("unsupported migration mode: %s" % mode)
        return MigrationTask(
            migration_id=uuid.uuid4().hex,
            request_id=request_id.strip(),
            instance_id=instance_id,
            job_name=job_name,
            source_pod_ip=source_pod,
            source_dp_ranks=source_ranks,
            target_pod_ip=target_pod,
            target_dp_ranks=target_ranks,
            timeout_sec=float(timeout_sec),
            mode=mode,
            created_at=time.time(),
        )

    def _run(self, task: MigrationTask) -> None:
        """Task body: RUNNING → placeholder → terminal state."""
        with self._lock:
            if task.state in TERMINAL_STATES:
                return
            task.state = RUNNING
        outcome = FAILED
        detail = ""
        try:
            outcome = run_migration(task.migration_id, task.cancel_event)
        except Exception as error:  # noqa: BLE001 - a task must always terminate
            logger.exception("Migration %s failed with an exception", task.migration_id)
            detail = str(error)
            outcome = FAILED
        with self._lock:
            if task.state in TERMINAL_STATES:
                # Cancelled while running: never let a late result overwrite it.
                logger.info(
                    "Migration %s kept state %s over late outcome %s",
                    task.migration_id,
                    task.state,
                    outcome,
                )
                return
            task.state = outcome
            task.detail = detail
        log = logger.info if outcome == SUCCEEDED else logger.error
        log("Migration %s finished: %s %s", task.migration_id, outcome, detail)

    def _prune(self) -> None:
        """Keep the registry bounded; called with the lock held."""
        if len(self._tasks) <= MAX_RETAINED_TASKS:
            return
        finished = [task for task in self._tasks.values() if task.state in TERMINAL_STATES]
        finished.sort(key=lambda task: task.created_at)
        for task in finished[: len(self._tasks) - MAX_RETAINED_TASKS]:
            if self._by_request.get(task.request_id) == task.migration_id:
                del self._by_request[task.request_id]
            self._tasks.pop(task.migration_id, None)
            self._threads.pop(task.migration_id, None)


_SERVICE = MigrationService()


def get_migration_service() -> MigrationService:
    """Return the process-wide migration service."""
    return _SERVICE
