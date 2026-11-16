# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# See the Mulan PSL v2 for more details.

"""Shared fixtures for the PodMigrationStrategy tests.

Deliberately NOT named ``test_*``: pytest must not collect this module. Every
strategy test builds its world from here so the fakes cannot drift apart.
"""

import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from motor.common.resources import InsStatus, Instance
from motor.common.resources.endpoint import Endpoint, EndpointStatus
from motor.common.resources.instance import ParallelConfig
from motor.config.controller import ControllerConfig
from motor.controller.api_client.migration_api_client import MIGRATION_PATH, MigrationApiClient, MigrationState
from motor.controller.fault_tolerance.dp_scale_down import get_ft_runtime_store
from motor.controller.fault_tolerance.pod_migration import PodMigrationContext, PodMigrationPlan
from motor.controller.fault_tolerance.restart_gate import RestartGate
from motor.controller.fault_tolerance.strategy.pod_migration import PodMigrationStrategy

POD_IPS = ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4"]
SOURCE_POD = "10.0.0.4"
SOURCE_RANK = 3
REBUILT_POD = "10.0.0.14"


def reset_all() -> None:
    get_ft_runtime_store().clear()
    RestartGate.reset()


def make_instance(instance_id: int = 11, dp_size: int = 4, job_name: str = "vllm-encode") -> Instance:
    """A live 4-pod instance whose every rank reports NORMAL."""
    instance = Instance(
        job_name=job_name,
        model_name="test-model",
        id=instance_id,
        role="encode",
        status=InsStatus.ACTIVE,
        parallel_config=ParallelConfig(dp_size=dp_size),
    )
    for rank in range(dp_size):
        pod_ip = POD_IPS[rank]
        instance.add_endpoints(
            pod_ip,
            {
                rank: Endpoint(
                    id=rank,
                    ip=pod_ip,
                    business_port="8000",
                    status=EndpointStatus.NORMAL,
                )
            },
        )
        instance.add_node_mgr(pod_ip, "8100", 1)
    return instance


def make_plan(instance_id: int = 11, job_name: str = "vllm-encode") -> PodMigrationPlan:
    return PodMigrationPlan(
        instance_id=instance_id,
        job_name=job_name,
        source_pod=SOURCE_POD,
        source_ranks=(SOURCE_RANK,),
        target_pod="10.0.0.1",
        target_ranks=(0,),
        fault_keys=("hw-" + SOURCE_POD,),
        fault_type="pod-failed",
        reason="test",
    )


def make_strategy(
    instance_id: int = 11,
    poll_interval_sec: float = 0.05,
    migration_timeout_sec: int = 30,
    rebuild_wait_timeout_sec: int = 30,
    degraded_hold_sec: int = 1800,
    pod_delete_timeout_sec: int = 5,
) -> PodMigrationStrategy:
    config = ControllerConfig()
    migration = config.fault_tolerance_config.pod_migration_config
    migration.enable_pod_migration = True
    migration.poll_interval_sec = poll_interval_sec
    migration.migration_timeout_sec = migration_timeout_sec
    migration.rebuild_wait_timeout_sec = rebuild_wait_timeout_sec
    migration.degraded_hold_sec = degraded_hold_sec
    migration.pod_delete_timeout_sec = pod_delete_timeout_sec
    plan = make_plan(instance_id)
    strategy = PodMigrationStrategy()
    strategy.bind_config(config)
    strategy.bind_context(
        PodMigrationContext(
            plan=plan,
            fallback_strategy="EngineRelaunchStrategy",
            fault_keys=plan.fault_keys,
        )
    )
    return strategy


class FakeMigrationTransport:
    """Imitate the NodeManager migration stub behind the single transport seam.

    ``POST /node-manager/migration`` answers PENDING (mandatory: the wait loop
    must run at least one poll). ``GET`` reports RUNNING until ``delay_sec``
    has passed since the create, then the final state. The cancel path is
    answered and recorded. Every call is appended to ``calls`` as
    ``(method, path)`` so tests can assert on the exact wire traffic.
    """

    def __init__(self, delay_sec: float = 0.2, final_state: MigrationState = MigrationState.SUCCEEDED):
        self.delay_sec = delay_sec
        self.final_state = final_state
        self.calls: list[tuple[str, str]] = []
        self._created_at: dict[str, float] = {}

    def __call__(self, method: str, node_mgr, path: str, payload, timeout: float) -> dict:
        self.calls.append((method, path))
        if path == MIGRATION_PATH and method == "POST":
            migration_id = "mig-0001"
            self._created_at[migration_id] = time.time()
            return {"migration_id": migration_id, "state": "PENDING", "mode": "stub"}
        if path.endswith("/cancel"):
            return {"migration_id": path.split("/")[-2], "state": "CANCELLED"}
        migration_id = path.rsplit("/", 1)[-1]
        started = self._created_at.get(migration_id, time.time())
        if time.time() - started < self.delay_sec:
            return {"migration_id": migration_id, "state": "RUNNING", "mode": "stub"}
        return {"migration_id": migration_id, "state": self.final_state.value, "mode": "stub"}

    def paths(self, method: str) -> list[str]:
        return [path for (verb, path) in self.calls if verb == method]

    def cancel_called(self) -> bool:
        return any(path.endswith("/cancel") for path in self.paths("POST"))


@contextmanager
def migration_world(instance, transport, publish_ok: bool = True, recycle_ok: bool = True):
    """Patch everything the strategy touches outside its own module.

    Yields a namespace with the recorded phase sequence, the stop calls and
    the patch handles, so tests can flip one outcome at a time.
    """
    store = get_ft_runtime_store()
    phases: list = []
    original_transition = store.transition

    def _recording_transition(ins_id, **kwargs):
        if "phase" in kwargs:
            phases.append(kwargs["phase"])
        return original_transition(ins_id, **kwargs)

    with (
        patch("motor.controller.core.instance_manager.InstanceManager") as mock_im_cls,
        patch("motor.controller.fault_tolerance.fault_manager.FaultManager") as mock_fm_cls,
        patch("motor.controller.fault_tolerance.strategy.pod_migration.ServingOverlay") as mock_overlay,
        patch("motor.controller.fault_tolerance.strategy.pod_migration.PodRecycle") as mock_recycle,
        patch("motor.controller.fault_tolerance.pod_lifecycle.NodeManagerApiClient") as mock_nm_client,
        patch.object(MigrationApiClient, "_request", transport),
        patch.object(store, "transition", _recording_transition),
    ):
        mock_im_cls.return_value.get_instance.return_value = instance
        mock_fm_cls.return_value.k8s_client = None
        mock_overlay.publish.return_value = publish_ok
        mock_overlay.publish_full_roster.return_value = publish_ok
        mock_recycle.mark_unhealthy.return_value = recycle_ok
        mock_recycle.wait_gone.return_value = recycle_ok
        stops: list[str] = []
        mock_nm_client.stop.side_effect = lambda node_mgr: stops.append(node_mgr.pod_ip) or True
        yield SimpleNamespace(
            phases=phases,
            stops=stops,
            overlay=mock_overlay,
            recycle=mock_recycle,
            instance_manager=mock_im_cls,
        )


def rebuild_after(delay_sec: float, instance: Instance):
    """Thread body: the rebuilt pod registers after ``delay_sec`` and refills its rank slot."""
    time.sleep(delay_sec)
    instance.add_endpoints(
        REBUILT_POD,
        {
            SOURCE_RANK: Endpoint(
                id=SOURCE_RANK,
                ip=REBUILT_POD,
                business_port="8000",
                status=EndpointStatus.NORMAL,
            )
        },
    )
    instance.add_node_mgr(REBUILT_POD, "8100", 1)
