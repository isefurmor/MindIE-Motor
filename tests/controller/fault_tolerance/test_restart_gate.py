# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#         http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Tests for the per-pod restart gate (the "give up restarting" mechanism)."""

import threading
from unittest.mock import patch

import pytest

from motor.controller.fault_tolerance.restart_gate import RestartGate


@pytest.fixture(autouse=True)
def clear_gate():
    RestartGate.reset()
    yield
    RestartGate.reset()


def test_blocked_pod_is_reported_and_listed():
    RestartGate.block_pod(1, "10.0.0.4", reason="pod_migration", ttl_sec=60)

    assert RestartGate.is_blocked(1, "10.0.0.4")
    assert RestartGate.blocked_pods(1) == ["10.0.0.4"]


def test_gate_is_scoped_to_one_instance():
    RestartGate.block_pod(1, "10.0.0.4", reason="pod_migration", ttl_sec=60)

    assert not RestartGate.is_blocked(2, "10.0.0.4")
    assert RestartGate.blocked_pods(2) == []


def test_expired_block_is_dropped_on_read():
    with patch("motor.controller.fault_tolerance.restart_gate.time.time", return_value=1000.0):
        RestartGate.block_pod(1, "10.0.0.4", reason="pod_migration", ttl_sec=5)

    with patch("motor.controller.fault_tolerance.restart_gate.time.time", return_value=1006.0):
        assert not RestartGate.is_blocked(1, "10.0.0.4")
        assert RestartGate.blocked_pods(1) == []


def test_renewal_extends_the_deadline():
    with patch("motor.controller.fault_tolerance.restart_gate.time.time", return_value=1000.0):
        RestartGate.block_pod(1, "10.0.0.4", reason="pod_migration", ttl_sec=5)
    with patch("motor.controller.fault_tolerance.restart_gate.time.time", return_value=1004.0):
        RestartGate.block_pod(1, "10.0.0.4", reason="pod_migration", ttl_sec=5)
        assert RestartGate.is_blocked(1, "10.0.0.4")
    with patch("motor.controller.fault_tolerance.restart_gate.time.time", return_value=1008.0):
        assert RestartGate.is_blocked(1, "10.0.0.4")


def test_empty_pod_ip_is_ignored():
    RestartGate.block_pod(1, "", reason="pod_migration", ttl_sec=60)

    assert RestartGate.blocked_pods(1) == []


def test_clear_drops_block_and_suppression():
    RestartGate.block_pod(1, "10.0.0.4", reason="pod_migration", ttl_sec=60)
    RestartGate.suppress_partial_loss(1, ttl_sec=60)

    RestartGate.clear(1)

    assert RestartGate.blocked_pods(1) == []
    assert not RestartGate.partial_loss_suppressed(1)


def test_partial_loss_suppression_is_independent_of_pod_blocks():
    RestartGate.suppress_partial_loss(1, ttl_sec=60)

    assert RestartGate.partial_loss_suppressed(1)
    assert RestartGate.blocked_pods(1) == []

    RestartGate.block_pod(1, "10.0.0.4", reason="pod_migration", ttl_sec=60)

    assert RestartGate.is_blocked(1, "10.0.0.4")
    assert RestartGate.partial_loss_suppressed(1)


def test_partial_loss_suppression_expires():
    with patch("motor.controller.fault_tolerance.restart_gate.time.time", return_value=1000.0):
        RestartGate.suppress_partial_loss(1, ttl_sec=10)

    with patch("motor.controller.fault_tolerance.restart_gate.time.time", return_value=1011.0):
        assert not RestartGate.partial_loss_suppressed(1)


def test_snapshot_reports_both_channels():
    RestartGate.block_pod(1, "10.0.0.4", reason="pod_migration", ttl_sec=60)
    RestartGate.suppress_partial_loss(2, ttl_sec=60)

    snapshot = RestartGate.snapshot()

    assert snapshot["1"]["blocked_pods"] == ["10.0.0.4"]
    assert snapshot["1"]["partial_loss_suppressed"] is True
    assert snapshot["2"]["blocked_pods"] == []
    assert snapshot["2"]["partial_loss_suppressed"] is True


def test_concurrent_block_and_unblock_keep_state_consistent():
    errors = []

    def worker(index: int) -> None:
        try:
            for _ in range(200):
                RestartGate.block_pod(1, "10.0.0.%d" % index, reason="pod_migration", ttl_sec=60)
                RestartGate.is_blocked(1, "10.0.0.%d" % index)
                RestartGate.blocked_pods(1)
                RestartGate.unblock_pod(1, "10.0.0.%d" % index)
        except Exception as error:  # noqa: BLE001 - surfaced through the assertion
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert RestartGate.blocked_pods(1) == []
