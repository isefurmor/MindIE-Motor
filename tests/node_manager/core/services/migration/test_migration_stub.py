# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#         http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Tests for the NodeManager migration placeholder (executor + task registry)."""

import threading

import pytest

from motor.node_manager.core.services.migration import executor, service
from motor.node_manager.core.services.migration.service import (
    CANCELLED,
    FAILED,
    PENDING,
    RUNNING,
    SUCCEEDED,
    MigrationRequestError,
    MigrationService,
)


def _payload(**overrides) -> dict:
    payload = {
        "request_id": "req-1",
        "instance_id": 7,
        "job_name": "vllm-encode",
        "source": {"pod_ip": "10.0.0.4", "dp_ranks": [3]},
        "target": {"pod_ip": "10.0.0.1", "dp_ranks": [0]},
        "options": {"timeout_sec": 30, "mode": "kv_and_request_state"},
    }
    payload.update(overrides)
    return payload


@pytest.fixture(autouse=True)
def fast_stub(monkeypatch):
    # The default 5 s delay is what proves the poll loop, but tests must not
    # spend it.
    monkeypatch.setenv(executor.DELAY_ENV, "0.2")
    monkeypatch.delenv(executor.OUTCOME_ENV, raising=False)
    yield
    service.get_migration_service().reset()


def test_create_then_succeed():
    svc = MigrationService()

    created = svc.create(_payload())

    assert created["state"] in {PENDING, RUNNING, SUCCEEDED}
    assert created["migration_id"]
    assert svc.wait_idle(5)
    final = svc.get(created["migration_id"])
    assert final is not None
    assert final["state"] == SUCCEEDED
    assert final["source"] == {"pod_ip": "10.0.0.4", "dp_ranks": [3]}


def test_create_is_idempotent_on_request_id():
    svc = MigrationService()

    first = svc.create(_payload())
    second = svc.create(_payload())

    assert first["migration_id"] == second["migration_id"]


def test_unknown_id_returns_none():
    svc = MigrationService()

    assert svc.get("missing") is None
    assert svc.cancel("missing") is None


def test_cancel_wins_over_late_success(monkeypatch):
    monkeypatch.setenv(executor.DELAY_ENV, "2")
    svc = MigrationService()

    created = svc.create(_payload())
    cancelled = svc.cancel(created["migration_id"])

    assert cancelled is not None
    assert cancelled["state"] == CANCELLED
    # The runner must not overwrite the cancel with its own outcome.
    assert svc.wait_idle(5)
    final = svc.get(created["migration_id"])
    assert final is not None
    assert final["state"] == CANCELLED


def test_cancel_after_terminal_state_is_a_noop(monkeypatch):
    monkeypatch.setenv(executor.OUTCOME_ENV, "FAILED")
    svc = MigrationService()

    created = svc.create(_payload())
    assert svc.wait_idle(5)

    after = svc.cancel(created["migration_id"])

    assert after is not None
    assert after["state"] == FAILED


def test_forced_failure_outcome(monkeypatch):
    monkeypatch.setenv(executor.OUTCOME_ENV, "FAILED")
    svc = MigrationService()

    created = svc.create(_payload())
    assert svc.wait_idle(5)

    final = svc.get(created["migration_id"])
    assert final is not None
    assert final["state"] == FAILED


def test_malformed_requests_are_rejected():
    svc = MigrationService()

    for payload in (
        _payload(request_id=""),
        _payload(instance_id="7"),
        _payload(source={"pod_ip": "", "dp_ranks": [3]}),
        _payload(source={"pod_ip": "10.0.0.4", "dp_ranks": []}),
        _payload(target={"pod_ip": "10.0.0.4", "dp_ranks": [0]}),
        _payload(options={"timeout_sec": 0}),
        _payload(options={"timeout_sec": 10, "mode": "copy-everything"}),
        "not-an-object",
    ):
        with pytest.raises(MigrationRequestError):
            svc.create(payload)


def test_api_create_returns_running_state_machine(monkeypatch):
    """A cancelled-but-not-yet-stopped task must not report SUCCEEDED."""

    started = threading.Event()
    release = threading.Event()

    def _slow_run(migration_id, cancel_event):
        started.set()
        release.wait(5)
        return SUCCEEDED if not cancel_event.is_set() else CANCELLED

    monkeypatch.setattr(service, "run_migration", _slow_run)
    svc = MigrationService()

    created = svc.create(_payload())
    assert started.wait(5)
    assert svc.get(created["migration_id"])["state"] == RUNNING

    svc.cancel(created["migration_id"])
    release.set()
    assert svc.wait_idle(5)
    assert svc.get(created["migration_id"])["state"] == CANCELLED


def test_executor_reports_cancelled_promptly(monkeypatch):
    monkeypatch.setattr(executor, "stub_delay_sec", lambda: 30.0)
    cancel_event = threading.Event()
    cancel_event.set()

    assert executor.run_migration("mig-1", cancel_event) == CANCELLED


def test_executor_default_delay_is_five_seconds():
    assert executor.STUB_DELAY_SEC == 5.0
