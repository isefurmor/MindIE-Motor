# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# See the Mulan PSL v2 for more details.

"""State-machine tests for PodMigrationStrategy.

Everything external (transport, k8s, recycle channel, serving overlay,
InstanceManager) is faked through ``pod_migration_harness``; only the strategy
state machine and the FT runtime store run for real.
"""

import threading
import time

from motor.controller.api_client.migration_api_client import MigrationState
from motor.controller.fault_tolerance.dp_scale_down import FtPhase, get_ft_runtime_store
from motor.controller.fault_tolerance.restart_gate import RestartGate

from tests.controller.fault_tolerance.pod_migration_harness import (
    SOURCE_POD,
    FakeMigrationTransport,
    make_instance,
    make_strategy,
    migration_world,
    rebuild_after,
    reset_all,
)


def test_happy_path_walks_the_phase_sequence_and_restores_the_roster():
    reset_all()
    instance = make_instance()
    transport = FakeMigrationTransport(delay_sec=0.2)
    strategy = make_strategy()

    rebuilder = threading.Thread(target=rebuild_after, args=(0.6, instance), daemon=True)
    rebuilder.start()
    try:
        with migration_world(instance, transport) as world:
            strategy.execute(11)
            phases = list(world.phases)
            stops = list(world.stops)
    finally:
        rebuilder.join(timeout=5)

    assert strategy.is_finished()
    assert not strategy.is_failed()
    assert _ordered(phases) == [
        FtPhase.MIGRATING,
        FtPhase.RECYCLING_POD,
        FtPhase.WAITING_REBUILD,
        FtPhase.NORMAL,
    ]
    assert stops == [SOURCE_POD]
    runtime = get_ft_runtime_store().get(11)
    assert runtime["phase"] == FtPhase.NORMAL.value
    assert runtime["pending_removed_ranks"] == []
    assert RestartGate.blocked_pods(11) == []
    assert RestartGate.partial_loss_suppressed(11) is False


def _ordered(phases):
    """Collapse the phase trace to the migration-relevant sequence."""
    wanted = {FtPhase.MIGRATING, FtPhase.RECYCLING_POD, FtPhase.WAITING_REBUILD, FtPhase.NORMAL}
    collapsed = []
    for phase in phases:
        if phase in wanted and (not collapsed or collapsed[-1] != phase):
            collapsed.append(phase)
    return collapsed


def test_failed_migration_never_stops_the_source_pod():
    """I1: the source is only recyclable after SUCCEEDED — never on failure."""
    reset_all()
    instance = make_instance()
    transport = FakeMigrationTransport(delay_sec=0.1, final_state=MigrationState.FAILED)
    strategy = make_strategy()

    with migration_world(instance, transport) as world:
        strategy.execute(11)
        phases = list(world.phases)
        stops = list(world.stops)

    assert strategy.is_finished()
    assert strategy.is_failed()
    assert stops == []
    world.recycle.mark_unhealthy.assert_not_called()
    assert FtPhase.RECYCLING_POD not in phases
    runtime = get_ft_runtime_store().get(11)
    assert runtime["phase"] == FtPhase.RECONFIGURING.value
    assert runtime["last_error"]
    assert RestartGate.blocked_pods(11) == []


def test_migration_timeout_cancels_and_fails_over_without_stop():
    reset_all()
    instance = make_instance()
    transport = FakeMigrationTransport(delay_sec=999)
    strategy = make_strategy(migration_timeout_sec=2, poll_interval_sec=0.2)

    with migration_world(instance, transport) as world:
        strategy.execute(11)
        stops = list(world.stops)

    assert strategy.is_finished()
    assert strategy.is_failed()
    assert transport.cancel_called()
    assert stops == []
    assert get_ft_runtime_store().get(11)["phase"] == FtPhase.RECONFIGURING.value


def test_rebuild_timeout_degrades_before_failing_over():
    """R12: the instance keeps serving on the survivors during the degraded hold."""
    reset_all()
    instance = make_instance()
    transport = FakeMigrationTransport(delay_sec=0.1)
    strategy = make_strategy(
        rebuild_wait_timeout_sec=1,
        degraded_hold_sec=1,
        poll_interval_sec=0.2,
    )

    with migration_world(instance, transport) as world:
        strategy.execute(11)
        stops = list(world.stops)
        overlay = world.overlay

    assert strategy.is_finished()
    assert strategy.is_failed()
    # source was recycled: the data had already migrated successfully
    assert stops == [SOURCE_POD]
    assert strategy._degraded is True
    runtime = get_ft_runtime_store().get(11)
    assert runtime["phase"] == FtPhase.RECONFIGURING.value
    # degraded publication happened, but never the full-roster one
    overlay.publish.assert_called()
    overlay.publish_full_roster.assert_not_called()


def test_stop_interrupts_cancels_and_releases_the_gate():
    reset_all()
    instance = make_instance()
    transport = FakeMigrationTransport(delay_sec=999)
    strategy = make_strategy(migration_timeout_sec=60, poll_interval_sec=0.2)

    worker = threading.Thread(target=strategy.execute, args=(11,), daemon=True)
    with migration_world(instance, transport):
        worker.start()
        time.sleep(0.5)
        strategy.stop()
        worker.join(timeout=10)

    assert not worker.is_alive()
    assert strategy.is_finished()
    assert transport.cancel_called()
    assert RestartGate.blocked_pods(11) == []
    assert RestartGate.partial_loss_suppressed(11) is False


def test_publication_failure_fails_over_before_any_stop():
    reset_all()
    instance = make_instance()
    transport = FakeMigrationTransport(delay_sec=0.1)
    strategy = make_strategy()

    with migration_world(instance, transport, publish_ok=False) as world:
        strategy.execute(11)
        phases = list(world.phases)
        stops = list(world.stops)

    assert strategy.is_finished()
    assert strategy.is_failed()
    assert stops == []
    assert _ordered(phases) == [FtPhase.MIGRATING]
    runtime = get_ft_runtime_store().get(11)
    assert runtime["phase"] == FtPhase.RECONFIGURING.value
    assert "publication" in str(runtime["last_error"])


def test_real_five_second_stub_wait_keeps_phase_migrating():
    """The full stub timing: 5s of RUNNING, polled at 1s, zero stop meanwhile."""
    reset_all()
    instance = make_instance()
    transport = FakeMigrationTransport(delay_sec=5.0)
    strategy = make_strategy(poll_interval_sec=1.0, migration_timeout_sec=30)

    rebuilder = threading.Thread(target=rebuild_after, args=(5.6, instance), daemon=True)
    rebuilder.start()
    observed = {}
    try:
        with migration_world(instance, transport) as world:
            worker = threading.Thread(target=strategy.execute, args=(11,), daemon=True)
            worker.start()
            time.sleep(1.5)
            observed["mid_phase"] = get_ft_runtime_store().get(11)["phase"]
            observed["mid_stops"] = list(world.stops)
            worker.join(timeout=20)
            observed["final_phase"] = get_ft_runtime_store().get(11)["phase"]
    finally:
        rebuilder.join(timeout=5)

    assert observed["mid_phase"] == FtPhase.MIGRATING.value
    assert observed["mid_stops"] == []
    # create + at least 4 polls inside the 5s window
    assert len(transport.paths("GET")) >= 4
    assert observed["final_phase"] == FtPhase.NORMAL.value
    assert strategy.is_finished()
    assert not strategy.is_failed()


def test_never_terminating_migration_times_out_with_cancel_and_zero_stop():
    reset_all()
    instance = make_instance()
    transport = FakeMigrationTransport(delay_sec=999)
    strategy = make_strategy(migration_timeout_sec=5, poll_interval_sec=0.5)

    started = time.time()
    with migration_world(instance, transport) as world:
        strategy.execute(11)
        stops = list(world.stops)

    assert 5 <= time.time() - started < 15
    assert strategy.is_finished()
    assert strategy.is_failed()
    assert transport.cancel_called()
    assert stops == []
