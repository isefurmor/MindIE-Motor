# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#         http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Tests for the annotation-based single-Pod recycle channel."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from motor.controller.fault_tolerance.k8s.k8s_client import PermissionDenied
from motor.controller.fault_tolerance.pod_recycle import (
    POD_STATUS_ANNOTATION_KEY,
    PodDeleteChannel,
    PodRecycle,
    build_unhealthy_value,
)


NAMESPACE = "mindie"


class _FakeV1:
    def __init__(self, list_error: Exception | None = None) -> None:
        self._list_error = list_error
        self.list_calls = 0

    def list_namespaced_pod(self, namespace, limit=None):  # noqa: ARG002 - API shape
        self.list_calls += 1
        if self._list_error is not None:
            raise self._list_error
        return SimpleNamespace(items=[])


class _FakeK8sClient:
    def __init__(
        self,
        pod_name: str | None = "vllm-encode-3",
        labels: dict | None = None,
        list_error: Exception | None = None,
        patch_error: Exception | None = None,
        patch_result: bool = True,
    ) -> None:
        self.v1 = _FakeV1(list_error)
        self._pod_name = pod_name
        self._labels = {"pod-rescheduling": "on"} if labels is None else labels
        self._patch_error = patch_error
        self._patch_result = patch_result
        self.patched: list[tuple] = []

    def is_available(self) -> bool:
        return True

    def get_pod_name_by_pod_ip(self, pod_ip: str, namespace: str) -> str | None:
        return self._pod_name

    def get_pod(self, name: str, namespace: str):
        return SimpleNamespace(metadata=SimpleNamespace(name=name, labels=self._labels))

    def patch_pod_annotation(self, name: str, key: str, value: str, namespace: str) -> bool:
        if self._patch_error is not None:
            raise self._patch_error
        self.patched.append((name, key, value, namespace))
        return self._patch_result


@pytest.fixture(autouse=True)
def reset_channel():
    PodRecycle.reset_channel()
    yield
    PodRecycle.reset_channel()


def test_unhealthy_value_strips_business_fault_suffix():
    # infer-operator treats a "pod-failed" suffix as a business fault and would
    # consume the retry budget instead of deleting the Pod.
    assert build_unhealthy_value("npu-hardware-fault-pod-failed") == "Unhealthy-npu-hardware-fault"
    assert build_unhealthy_value("npu-hardware-fault") == "Unhealthy-npu-hardware-fault"
    assert build_unhealthy_value("") == "Unhealthy-hardware-fault"


def test_detect_channel_requires_kubernetes_client():
    assert PodRecycle.detect_channel(None, NAMESPACE) == PodDeleteChannel.UNAVAILABLE
    assert PodRecycle.available(None, NAMESPACE) is False


def test_detect_channel_requires_namespace():
    client = _FakeK8sClient()

    assert PodRecycle.detect_channel(client, "") == PodDeleteChannel.UNAVAILABLE


def test_detect_channel_rejects_missing_list_permission():
    client = _FakeK8sClient(list_error=PermissionDenied("forbidden"))

    assert PodRecycle.detect_channel(client, NAMESPACE) == PodDeleteChannel.UNAVAILABLE
    assert PodRecycle.available(client, NAMESPACE) is False


def test_detect_channel_is_probed_once():
    client = _FakeK8sClient()

    assert PodRecycle.available(client, NAMESPACE) is True
    assert PodRecycle.available(client, NAMESPACE) is True
    assert client.v1.list_calls == 1


def test_mark_unhealthy_patches_expected_annotation():
    client = _FakeK8sClient()

    assert PodRecycle.mark_unhealthy(client, "10.0.0.4", "npu-hardware-fault", NAMESPACE) is True
    assert client.patched == [
        ("vllm-encode-3", POD_STATUS_ANNOTATION_KEY, "Unhealthy-npu-hardware-fault", NAMESPACE)
    ]


def test_mark_unhealthy_treats_missing_pod_as_recycled():
    client = _FakeK8sClient(pod_name=None)

    assert PodRecycle.mark_unhealthy(client, "10.0.0.4", "npu-hardware-fault", NAMESPACE) is True
    assert client.patched == []


def test_mark_unhealthy_refuses_pod_without_pod_rescheduling_label():
    # Without the label the operator rebuilds the whole instance, which is the
    # exact blast radius this feature exists to avoid.
    client = _FakeK8sClient(labels={"pod-rescheduling": "off"})

    assert PodRecycle.mark_unhealthy(client, "10.0.0.4", "npu-hardware-fault", NAMESPACE) is False
    assert client.patched == []


def test_mark_unhealthy_reports_permission_denied_without_raising():
    client = _FakeK8sClient(patch_error=PermissionDenied("cannot patch"))

    assert PodRecycle.mark_unhealthy(client, "10.0.0.4", "npu-hardware-fault", NAMESPACE) is False


def test_wait_gone_returns_true_once_pod_disappears():
    client = _FakeK8sClient(pod_name="vllm-encode-3")
    calls = {"count": 0}

    def _get_pod_name_by_pod_ip(pod_ip: str, namespace: str) -> str | None:
        calls["count"] += 1
        return None if calls["count"] >= 2 else "vllm-encode-3"

    client.get_pod_name_by_pod_ip = _get_pod_name_by_pod_ip

    assert PodRecycle.wait_gone(client, "10.0.0.4", 5, NAMESPACE) is True
    assert calls["count"] >= 2


def test_wait_gone_times_out_when_pod_stays():
    client = _FakeK8sClient(pod_name="vllm-encode-3")

    assert PodRecycle.wait_gone(client, "10.0.0.4", 1, NAMESPACE) is False


def test_wait_gone_requires_namespace():
    client = _FakeK8sClient()

    assert PodRecycle.wait_gone(client, "10.0.0.4", 1, "") is False


def test_wait_gone_honours_cancel_of_channel_probe():
    with patch("motor.controller.fault_tolerance.pod_recycle.time.sleep"):
        client = _FakeK8sClient(pod_name="vllm-encode-3")
        assert PodRecycle.wait_gone(client, "10.0.0.4", 0, NAMESPACE) is False
