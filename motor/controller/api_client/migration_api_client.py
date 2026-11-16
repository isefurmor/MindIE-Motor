# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#         http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Client for the NodeManager pod-migration endpoints.

The migration execution body belongs to NodeManager (``services/migration``);
today it is a five-second no-op that reports SUCCEEDED, which is enough to
validate the Controller-side chain end to end on a real server. The Controller
therefore has no "stub mode": every call goes over real HTTP/TLS to the faulty
pod's NodeManager, addressed exactly like ``/node-manager/stop``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum

from motor.common.http.http_client import HttpStatusError, SafeHTTPSClient
from motor.common.logger import get_logger
from motor.common.resources.instance import NodeManagerInfo
from motor.controller.api_client.node_manager_api_client import build_client_args


logger = get_logger(__name__)

MIGRATION_PATH = "/node-manager/migration"


class MigrationState(str, Enum):
    """States reported by the NodeManager migration endpoints."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TERMINAL_STATES = frozenset({MigrationState.SUCCEEDED, MigrationState.FAILED, MigrationState.CANCELLED})


@dataclass(frozen=True)
class MigrationHandle:
    """One migration task as reported by NodeManager."""

    migration_id: str
    state: MigrationState
    detail: str = ""
    # "stub" when NodeManager runs the five-second placeholder, "native" once
    # the real data plane lands. Display/alerting only — never a decision input.
    mode: str = ""

    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_STATES


@dataclass(frozen=True)
class MigrationRequest:
    """Wire format of ``POST /node-manager/migration`` (contract 7.1)."""

    request_id: str
    instance_id: int
    job_name: str
    source_pod_ip: str
    source_dp_ranks: tuple[int, ...]
    target_pod_ip: str
    target_dp_ranks: tuple[int, ...]
    timeout_sec: float
    mode: str = "kv_and_request_state"

    def to_payload(self) -> dict:
        return {
            "request_id": self.request_id,
            "instance_id": self.instance_id,
            "job_name": self.job_name,
            "source": {"pod_ip": self.source_pod_ip, "dp_ranks": list(self.source_dp_ranks)},
            "target": {"pod_ip": self.target_pod_ip, "dp_ranks": list(self.target_dp_ranks)},
            "options": {"timeout_sec": self.timeout_sec, "mode": self.mode},
        }


class MigrationClientError(RuntimeError):
    """Permanent migration client failure (bad request / undecodable response)."""


def _parse_handle(payload: object, fallback_id: str = "") -> MigrationHandle:
    """Decode one NodeManager response, failing closed on unknown states."""
    if not isinstance(payload, dict):
        raise MigrationClientError("migration response is not an object")
    raw_state = str(payload.get("state", "")).upper()
    try:
        state = MigrationState(raw_state)
    except ValueError as error:
        # An unknown state is treated as a failure: guessing "still running"
        # would let a broken server hold the migration budget to the deadline.
        raise MigrationClientError("unknown migration state: %s" % raw_state) from error
    return MigrationHandle(
        migration_id=str(payload.get("migration_id", "") or fallback_id),
        state=state,
        detail=str(payload.get("detail", "") or ""),
        mode=str(payload.get("mode", "") or ""),
    )


class MigrationApiClient:
    """Dispatch / poll / cancel one pod-migration task on a NodeManager."""

    @staticmethod
    def _request(method: str, node_mgr: NodeManagerInfo, path: str, payload: dict | None, timeout: float) -> dict:
        """Single transport seam: L2 replaces only this method.

        Keeping every request behind one helper means the retry, decoding and
        error-classification logic above/below still runs for real in tests.
        """
        client = SafeHTTPSClient(**build_client_args(node_mgr), timeout=timeout)
        try:
            if method == "GET":
                return client.get(path)
            return client.post(path, data=payload or {})
        finally:
            client.close()

    @staticmethod
    def _is_retryable(error: BaseException) -> bool:
        """4xx and undecodable responses are final; everything else may retry."""
        if isinstance(error, HttpStatusError):
            return error.status_code >= 500
        if isinstance(error, MigrationClientError):
            return False
        return True

    @classmethod
    def create(cls, node_mgr: NodeManagerInfo, req: MigrationRequest, timeout_sec: float, max_attempts: int = 1):
        """POST the migration task. The idempotency key is fixed by the caller."""
        last_error: BaseException | None = None
        for attempt in range(1, max(int(max_attempts), 1) + 1):
            try:
                payload = cls._request("POST", node_mgr, MIGRATION_PATH, req.to_payload(), timeout_sec)
                handle = _parse_handle(payload)
                logger.info(
                    "Migration task created: instance=%d id=%s state=%s mode=%s source=%s target=%s",
                    req.instance_id,
                    handle.migration_id,
                    handle.state.value,
                    handle.mode,
                    req.source_pod_ip,
                    req.target_pod_ip,
                )
                return handle
            except Exception as error:  # noqa: BLE001 - classified below
                last_error = error
                if not cls._is_retryable(error) or attempt >= max_attempts:
                    break
                backoff = float(2 ** (attempt - 1))
                logger.warning(
                    "Migration create failed (attempt %d/%d), retrying in %ss: %s",
                    attempt,
                    max_attempts,
                    backoff,
                    error,
                )
                time.sleep(backoff)
        raise MigrationClientError("migration create failed: %s" % last_error) from last_error

    @classmethod
    def query(cls, node_mgr: NodeManagerInfo, migration_id: str, timeout_sec: float) -> MigrationHandle:
        """GET the current state of one task."""
        payload = cls._request("GET", node_mgr, "%s/%s" % (MIGRATION_PATH, migration_id), None, timeout_sec)
        return _parse_handle(payload, fallback_id=migration_id)

    @classmethod
    def cancel(cls, node_mgr: NodeManagerInfo, migration_id: str, timeout_sec: float) -> bool:
        """Best-effort cancellation. Never raises: the caller is already failing."""
        try:
            cls._request("POST", node_mgr, "%s/%s/cancel" % (MIGRATION_PATH, migration_id), {}, timeout_sec)
            logger.info("Migration task cancelled: id=%s", migration_id)
            return True
        except Exception as error:  # noqa: BLE001 - cancellation is best effort
            logger.warning("Migration cancel failed: id=%s error=%s", migration_id, error)
            return False
