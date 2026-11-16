# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#         http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Tests for the faulty-Pod migration decision layer.

Pure logic only: no HTTP, no Kubernetes. Every rejection path of the planner is
exercised here so a missing migration can always be explained.
"""

from types import SimpleNamespace

from motor.common.resources import InsStatus, Instance
from motor.common.resources.endpoint import Endpoint, EndpointStatus, Workload
from motor.common.resources.instance import NodeManagerInfo
from motor.config.controller import ControllerConfig
from motor.controller.fault_tolerance.dp_scale_down import ScaleDownContext
from motor.controller.fault_tolerance.fault_types import FaultLevel
from motor.controller.fault_tolerance.pod_migration import (
    PodMigrationPlanner,
    Restartability,
    RestartabilityResolver,
    gate_ttl_sec,
)


POD_A = "10.0.0.1"
POD_B = "10.0.0.2"
POD_C = "10.0.0.3"
POD_D = "10.0.0.4"


def _config(*, enabled: bool = True, **overrides) -> ControllerConfig:
    config = ControllerConfig()
    migration = config.fault_tolerance_config.pod_migration_config
    migration.enable_pod_migration = enabled
    for name, value in overrides.items():
        setattr(migration, name, value)
    return config


def _instance(pod_ranks: dict[str, list[int]], workload: dict[str, float] | None = None) -> Instance:
    parallel_config = SimpleNamespace(dp_size=sum(len(ranks) for ranks in pod_ranks.values()))
    instance = Instance(
        job_name="vllm-encode",
        model_name="model",
        id=11,
        role="encode",
        status=InsStatus.ACTIVE,
        parallel_config=parallel_config,
    )
    for pod_ip, ranks in pod_ranks.items():
        score = (workload or {}).get(pod_ip, 0.0)
        endpoints = {
            rank: Endpoint(
                id=rank,
                ip=pod_ip,
                business_port="8000",
                status=EndpointStatus.NORMAL,
                workload=Workload(active_tokens=score),
            )
            for rank in ranks
        }
        instance.add_endpoints(pod_ip, endpoints)
        instance.add_node_mgr(pod_ip, "8100", len(ranks))
    return instance


def _hardware_context(affected: list[int], **overrides) -> ScaleDownContext:
    base = dict(
        pending_removed_ranks=tuple(sorted(affected)),
        source="hardware",
        hardware_fault_observed=True,
        hardware_mapping_complete=True,
        hardware_affected_ranks=tuple(sorted(affected)),
        engine_fault_observed=True,
        engine_recovery_eligible=True,
    )
    base.update(overrides)
    return ScaleDownContext(**base)


def _plan(instance, context, config, node_ready=True, delete_channel=True, runtime=None):
    return PodMigrationPlanner.plan(
        instance,
        context,
        config,
        runtime=runtime,
        node_ready_lookup=lambda pod_ip: node_ready,
        delete_channel_available=delete_channel,
    )


def test_whole_pod_fault_produces_a_plan():
    instance = _instance({POD_A: [0], POD_B: [1], POD_C: [2], POD_D: [3]})

    plan = _plan(instance, _hardware_context([3]), _config())

    assert plan is not None
    assert plan.source_pod == POD_D
    assert plan.source_ranks == (3,)
    assert plan.target_pod in {POD_A, POD_B, POD_C}
    assert plan.instance_id == 11
    assert plan.job_name == "vllm-encode"
    assert plan.all_ranks == (3, plan.target_ranks[0])


def test_disabled_switch_never_plans():
    instance = _instance({POD_A: [0], POD_B: [1]})

    assert _plan(instance, _hardware_context([1]), _config(enabled=False)) is None


def test_partial_pod_coverage_is_rejected():
    # Two ranks on the same pod, only one of them reported: migrating half a
    # pod would leave the survivor with a rank whose data is gone.
    instance = _instance({POD_A: [0, 1], POD_B: [2]})

    assert _plan(instance, _hardware_context([1]), _config()) is None


def test_two_faulty_pods_are_rejected():
    instance = _instance({POD_A: [0], POD_B: [1], POD_C: [2]})

    assert _plan(instance, _hardware_context([1, 2]), _config()) is None


def test_no_surviving_pod_is_rejected():
    instance = _instance({POD_A: [0]})

    assert _plan(instance, _hardware_context([0]), _config()) is None


def test_incomplete_hardware_mapping_is_rejected():
    instance = _instance({POD_A: [0], POD_B: [1]})

    assert _plan(instance, _hardware_context([1], hardware_mapping_complete=False), _config()) is None


def test_missing_delete_channel_is_rejected():
    # Without the annotation channel the pod can be stopped but never removed,
    # which would turn "migrate + rebuild" back into "restart in place".
    instance = _instance({POD_A: [0], POD_B: [1]})

    assert _plan(instance, _hardware_context([1]), _config(), delete_channel=False) is None


def test_engine_evidence_can_be_required():
    instance = _instance({POD_A: [0], POD_B: [1]})

    assert (
        _plan(
            instance,
            _hardware_context([1], engine_fault_observed=False),
            _config(require_engine_evidence=True),
        )
        is None
    )
    assert (
        _plan(
            instance,
            _hardware_context([1], engine_fault_observed=False),
            _config(require_engine_evidence=False),
        )
        is not None
    )


def test_not_ready_node_is_rejected_when_local_fault_required():
    instance = _instance({POD_A: [0], POD_B: [1]})

    assert _plan(instance, _hardware_context([1]), _config(require_local_fault=True), node_ready=False) is None
    assert _plan(instance, _hardware_context([1]), _config(require_local_fault=False), node_ready=False) is not None


def test_unknown_node_status_is_rejected_when_local_fault_required():
    instance = _instance({POD_A: [0], POD_B: [1]})

    assert _plan(instance, _hardware_context([1]), _config(require_local_fault=True), node_ready=None) is None


def test_inactive_instance_is_rejected():
    instance = _instance({POD_A: [0], POD_B: [1]})
    instance.status = InsStatus.INACTIVE

    assert _plan(instance, _hardware_context([1]), _config()) is None


def test_target_selection_prefers_least_loaded_surviving_pod():
    instance = _instance(
        {POD_A: [0], POD_B: [1], POD_C: [2]},
        workload={POD_A: 90.0, POD_B: 5.0, POD_C: 40.0},
    )

    plan = _plan(instance, _hardware_context([2]), _config())

    assert plan is not None
    assert plan.target_pod == POD_B


def test_explicit_target_must_be_a_valid_survivor():
    instance = _instance({POD_A: [0], POD_B: [1], POD_C: [2]})

    missing = _plan(instance, _hardware_context([2]), _config(target_selection="explicit", target_pod_ip=POD_D))
    assert missing is None

    chosen = _plan(instance, _hardware_context([2]), _config(target_selection="explicit", target_pod_ip=POD_A))
    assert chosen is not None
    assert chosen.target_pod == POD_A


def test_abnormal_target_is_excluded():
    instance = _instance({POD_A: [0], POD_B: [1]})
    instance.endpoints[POD_A][0].status = EndpointStatus.ABNORMAL

    assert _plan(instance, _hardware_context([1]), _config()) is None


def test_attempts_exhausted_stops_the_rebuild_loop():
    instance = _instance({POD_A: [0], POD_B: [1]})
    runtime = {"migration_attempts": {"1": 1.0, "2": 1.0, "3": 1.0}}

    assert _plan(instance, _hardware_context([1]), _config(max_migration_attempts=3), runtime=runtime) is None
    assert _plan(instance, _hardware_context([1]), _config(max_migration_attempts=4), runtime=runtime) is not None


def test_stale_attempts_fall_outside_the_window():
    instance = _instance({POD_A: [0], POD_B: [1]})
    runtime = {"migration_attempts": {"1": 1.0, "2": 1.0, "3": 1.0}}

    # Timestamps around epoch 1970 are far outside any attempt window.
    assert _plan(instance, _hardware_context([1]), _config(max_migration_attempts=1), runtime=runtime) is not None


def test_a2_pd_isolation_is_never_migrated():
    instance = _instance({POD_A: [0], POD_B: [1]})
    config = _config()
    config.hardware_type = "800I-A2"

    from unittest.mock import patch

    with patch(
        "motor.controller.fault_tolerance.pod_migration.instance_requires_a2_linkdown_l6",
        return_value=True,
    ):
        assert _plan(instance, _hardware_context([1]), config) is None


def test_restartability_classification():
    instance = _instance({POD_A: [0], POD_B: [1]})
    context = _hardware_context([1])

    assert RestartabilityResolver.classify(context, True) == Restartability.NOT_RESTARTABLE_LOCAL
    assert RestartabilityResolver.classify(context, False) == Restartability.NOT_RESTARTABLE_GLOBAL
    assert RestartabilityResolver.classify(context, None) == Restartability.UNKNOWN
    assert RestartabilityResolver.classify(_hardware_context([1], hardware_mapping_complete=False), True) == (
        Restartability.NOT_RESTARTABLE_GLOBAL
    )
    assert RestartabilityResolver.classify(ScaleDownContext(), True, FaultLevel.L2) == Restartability.RESTARTABLE
    assert instance is not None


def test_gate_ttl_covers_every_step_of_the_round():
    config = _config()
    migration = config.fault_tolerance_config.pod_migration_config

    expected = (
        migration.migration_timeout_sec
        + migration.recycle_wait_timeout_sec
        + migration.rebuild_wait_timeout_sec
        + migration.degraded_hold_sec
        + 60
    )
    assert gate_ttl_sec(migration) == float(expected)

    migration.restart_gate_ttl_sec = 90
    assert gate_ttl_sec(migration) == 90.0


def test_plan_records_expected_ranks():
    instance = _instance({POD_A: [0, 1], POD_B: [2, 3]})

    plan = _plan(instance, _hardware_context([2, 3]), _config())

    assert plan is not None
    assert plan.source_pod == POD_B
    assert plan.source_ranks == (2, 3)
    assert plan.target_pod == POD_A
    assert plan.target_ranks == (0, 1)


def test_node_manager_info_helper_is_available():
    instance = _instance({POD_A: [0]})
    assert isinstance(instance.node_managers[0], NodeManagerInfo)
