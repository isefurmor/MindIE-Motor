# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#         http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Placeholder body of the faulty-Pod data migration.

The real data plane (KV cache + in-flight request hand-off between two DP
ranks on different Pods) is a separate development item. This module keeps the
contract that the Controller already relies on:

* it blocks for a bounded amount of time,
* it can be cancelled promptly,
* it reports one of ``SUCCEEDED`` / ``FAILED`` / ``CANCELLED``.

Linking the Controller chain end to end only needs those three properties,
which is why the placeholder is here — in NodeManager, behind the same HTTP,
TLS, retry and decoding path the real implementation will use — instead of
inside the Controller.
"""

import os
import threading
import time

from motor.common.logger import get_logger


logger = get_logger(__name__)

#: Fixed pad so the Controller poll loop has something to observe. The
#: Controller default poll interval is 1 s, so 5 s means four intermediate
#: polls — enough to prove the wait, the status decode and the gate renewal
#: really run.
STUB_DELAY_SEC = 5.0

#: Environment overrides, test/lab only.
DELAY_ENV = "MOTOR_MIGRATION_STUB_DELAY_SEC"
OUTCOME_ENV = "MOTOR_MIGRATION_STUB_OUTCOME"

_SLEEP_SLICE_SEC = 0.1


def stub_delay_sec() -> float:
    """Return the configured placeholder duration (default 5 s)."""
    raw = os.getenv(DELAY_ENV, "").strip()
    if not raw:
        return STUB_DELAY_SEC
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring invalid %s=%s", DELAY_ENV, raw)
        return STUB_DELAY_SEC
    return max(value, 0.0)


def run_migration(migration_id: str, cancel_event: threading.Event) -> str:
    """Run the placeholder migration and return its final state.

    TODO(migration-data-plane): replace the sleep with the real hand-off
    (freeze the source rank, drain its request state, stream the KV blocks to
    the target rank, confirm the target is serving the migrated blocks) and map
    every failure to ``FAILED`` with a ``detail`` string.

    Returns:
        ``SUCCEEDED``, ``FAILED`` or ``CANCELLED``.
    """
    delay = stub_delay_sec()
    logger.info("Migration %s: placeholder started (delay=%ss)", migration_id, delay)
    deadline = time.monotonic() + delay
    while True:
        if cancel_event.is_set():
            logger.info("Migration %s: placeholder cancelled", migration_id)
            return "CANCELLED"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if cancel_event.wait(min(remaining, _SLEEP_SLICE_SEC)):
            logger.info("Migration %s: placeholder cancelled", migration_id)
            return "CANCELLED"

    outcome = os.getenv(OUTCOME_ENV, "").strip().upper()
    if outcome in {"SUCCEEDED", "FAILED", "CANCELLED"}:
        # Negative-path injection for lab runs: prove the Controller fails over
        # and releases the gate instead of waiting on a green path.
        logger.warning("Migration %s: placeholder forced outcome %s", migration_id, outcome)
        return outcome
    logger.info("Migration %s: placeholder finished", migration_id)
    return "SUCCEEDED"
