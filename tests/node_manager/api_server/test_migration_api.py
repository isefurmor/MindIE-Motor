# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#         http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""HTTP contract tests for the NodeManager migration endpoints.

Uses FastAPI TestClient against the real app object: no port is bound, but the
request parsing, status mapping and the task registry all run for real.
"""

import os
import sys

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("USER_CONFIG_PATH", "tests/jsons/useruser_config.json")
os.environ.setdefault("ROLE", "both")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from motor.node_manager.api_server.node_manager_api import app  # noqa: E402
from motor.node_manager.core.services.migration import executor  # noqa: E402
from motor.node_manager.core.services.migration.service import (  # noqa: E402
    CANCELLED,
    FAILED,
    SUCCEEDED,
    get_migration_service,
)


@pytest.fixture(autouse=True)
def fast_stub(monkeypatch):
    monkeypatch.setenv(executor.DELAY_ENV, "0.2")
    monkeypatch.delenv(executor.OUTCOME_ENV, raising=False)
    yield
    get_migration_service().reset()


@pytest.fixture
def client():
    return TestClient(app)


def _payload(**overrides) -> dict:
    payload = {
        "request_id": "req-api-1",
        "instance_id": 7,
        "job_name": "vllm-encode",
        "source": {"pod_ip": "10.0.0.4", "dp_ranks": [3]},
        "target": {"pod_ip": "10.0.0.1", "dp_ranks": [0]},
        "options": {"timeout_sec": 30, "mode": "kv_and_request_state"},
    }
    payload.update(overrides)
    return payload


def test_create_poll_and_finish(client):
    created = client.post("/node-manager/migration", json=_payload())
    assert created.status_code == 200
    body = created.json()
    assert body["state"] in {"PENDING", "RUNNING", "SUCCEEDED"}
    migration_id = body["migration_id"]

    assert get_migration_service().wait_idle(5)

    polled = client.get("/node-manager/migration/%s" % migration_id)
    assert polled.status_code == 200
    assert polled.json()["state"] == SUCCEEDED


def test_retry_with_same_request_id_returns_same_task(client):
    first = client.post("/node-manager/migration", json=_payload()).json()
    second = client.post("/node-manager/migration", json=_payload()).json()

    assert first["migration_id"] == second["migration_id"]


def test_unknown_id_is_404(client):
    assert client.get("/node-manager/migration/nope").status_code == 404
    assert client.post("/node-manager/migration/nope/cancel").status_code == 404


def test_malformed_body_is_400(client):
    response = client.post("/node-manager/migration", json={"request_id": "x"})

    assert response.status_code == 400


def test_cancel_returns_cancelled_state(client, monkeypatch):
    monkeypatch.setenv(executor.DELAY_ENV, "2")
    migration_id = client.post("/node-manager/migration", json=_payload()).json()["migration_id"]

    cancelled = client.post("/node-manager/migration/%s/cancel" % migration_id)

    assert cancelled.status_code == 200
    assert cancelled.json()["state"] == CANCELLED
    assert get_migration_service().wait_idle(5)
    assert client.get("/node-manager/migration/%s" % migration_id).json()["state"] == CANCELLED


def test_forced_failure_is_reported(client, monkeypatch):
    monkeypatch.setenv(executor.OUTCOME_ENV, "FAILED")
    migration_id = client.post("/node-manager/migration", json=_payload()).json()["migration_id"]

    assert get_migration_service().wait_idle(5)
    assert client.get("/node-manager/migration/%s" % migration_id).json()["state"] == FAILED
