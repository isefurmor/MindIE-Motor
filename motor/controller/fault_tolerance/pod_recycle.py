# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#         http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Make one faulty Pod actually disappear, without calling delete.

``/node-manager/stop`` only makes the container exit; kubelet then restarts it
in the same Pod on the same node, i.e. the same broken card. The only component
able to remove a single Pod in a MindCluster deployment is infer-operator's
pod-level rescheduling, triggered by a ``pod-status: Unhealthy-*`` annotation.
So Motor "reports" the fault and the operator performs the deletion.

The channel is validated at startup: a missing ``pods: patch`` permission or a
pod outside the operator's management degenerates to ``UNAVAILABLE``, and the
planner then refuses to produce a migration plan at all — a stopped-but-present
faulty pod would be strictly worse than the current behaviour.
"""

from __future__ import annotations

import os
import time
from enum import Enum
from typing import Any

from motor.common.logger import get_logger
from motor.controller.fault_tolerance.k8s.k8s_client import PermissionDenied


logger = get_logger(__name__)

# ascend-common: ResourceNamePrefix + "pod-status"
POD_STATUS_ANNOTATION_KEY = "huawei.com/pod-status"
POD_RESCHEDULING_LABEL = "pod-rescheduling"
# Values accepted by infer-operator's isValidFaultPod (must start with Unhealthy,
# must NOT end with "pod-failed" — that suffix means business-fault retry budget).
UNHEALTHY_PREFIX = "Unhealthy"
BUSINESS_FAULT_SUFFIX = "pod-failed"


class PodDeleteChannel(str, Enum):
    """How a single faulty Pod can be removed in this deployment."""

    OPERATOR_ANNOTATION = "operator-annotation"
    NM_SELF = "nm-self"
    UNAVAILABLE = "unavailable"


def pod_namespace() -> str:
    """Namespace the Controller runs in (pods are patched in the same one)."""
    return os.getenv("POD_NAMESPACE", "").strip()


def build_unhealthy_value(fault_type: str) -> str:
    """Return ``Unhealthy-<faultType>`` with a business-fault-safe suffix."""
    normalized = (fault_type or "").strip().replace(" ", "-")
    if not normalized:
        normalized = "hardware-fault"
    if normalized.endswith(BUSINESS_FAULT_SUFFIX):
        # Never let a hardware verdict look like a business fault: the operator
        # would then require (and consume) the fault-retry-times budget.
        normalized = normalized[: -len(BUSINESS_FAULT_SUFFIX)].rstrip("-") or "hardware-fault"
    return "%s-%s" % (UNHEALTHY_PREFIX, normalized)


class PodRecycle:
    """Annotation-based single-Pod removal channel."""

    _channel: PodDeleteChannel | None = None

    @classmethod
    def detect_channel(cls, k8s_client: Any, namespace: str | None = None) -> PodDeleteChannel:
        """Probe once whether this deployment supports single-Pod deletion."""
        cls._channel = PodDeleteChannel.UNAVAILABLE
        target_namespace = namespace if namespace is not None else pod_namespace()
        if k8s_client is None or not getattr(k8s_client, "is_available", lambda: False)():
            logger.warning("Pod recycle channel unavailable: kubernetes client is not available")
            return cls._channel
        if not target_namespace:
            logger.warning("Pod recycle channel unavailable: POD_NAMESPACE is empty")
            return cls._channel
        # Cheap real check: the Controller ServiceAccount must at least be able
        # to list pods. A 403 here would also fail every pod-name lookup later,
        # so refusing the channel now is the honest answer.
        try:
            k8s_client.v1.list_namespaced_pod(target_namespace, limit=1)
        except Exception as error:  # noqa: BLE001 - any failure means "not usable"
            logger.warning("Pod recycle channel unavailable: cannot list pods in %s (%s)", target_namespace, error)
            return cls._channel
        cls._channel = PodDeleteChannel.OPERATOR_ANNOTATION
        logger.info("Pod recycle channel: %s (namespace=%s)", cls._channel.value, target_namespace)
        return cls._channel

    @classmethod
    def reset_channel(cls) -> None:
        """Forget the probe result (tests and config reload)."""
        cls._channel = None

    @classmethod
    def channel(cls) -> PodDeleteChannel:
        return cls._channel or PodDeleteChannel.UNAVAILABLE

    @classmethod
    def available(cls, k8s_client: Any, namespace: str | None = None) -> bool:
        """Whether the planner may produce a migration plan at all."""
        if cls._channel is None:
            cls.detect_channel(k8s_client, namespace)
        return cls._channel == PodDeleteChannel.OPERATOR_ANNOTATION

    @classmethod
    def mark_unhealthy(cls, k8s_client: Any, pod_ip: str, fault_type: str, namespace: str | None = None) -> bool:
        """Patch ``pod-status: Unhealthy-<faultType>`` so the operator deletes the pod.

        Returns True when the annotation was applied or the pod is already gone.
        """
        target_namespace = namespace if namespace is not None else pod_namespace()
        if k8s_client is None or not target_namespace:
            logger.error("Cannot mark pod %s unhealthy: kubernetes client/namespace unavailable", pod_ip)
            return False
        pod_name = k8s_client.get_pod_name_by_pod_ip(pod_ip, target_namespace)
        if not pod_name:
            # Already deleted by something else: the desired end state holds.
            logger.info("Pod with IP %s no longer exists, treating as recycled", pod_ip)
            return True
        if not cls._pod_is_recyclable(k8s_client, pod_name, target_namespace):
            return False
        value = build_unhealthy_value(fault_type)
        try:
            patched = k8s_client.patch_pod_annotation(pod_name, POD_STATUS_ANNOTATION_KEY, value, target_namespace)
        except PermissionDenied as error:
            logger.error("Pod status annotation rejected (RBAC): %s", error)
            return False
        if patched:
            logger.warning(
                "pod_status annotation patched: pod=%s value=%s (operator will delete this pod)",
                pod_name,
                value,
            )
        return patched

    @classmethod
    def _pod_is_recyclable(cls, k8s_client: Any, pod_name: str, namespace: str) -> bool:
        """Guard against the annotation taking the whole instance down.

        Without the ``pod-rescheduling: on`` label, infer-operator falls back to
        instance-level rescheduling and rebuilds every pod of the instance —
        the same damage as a partial-loss shutdown, but much harder to trace.
        """
        pod = k8s_client.get_pod(pod_name, namespace)
        if pod is None:
            return True
        metadata = getattr(pod, "metadata", None)
        labels = getattr(metadata, "labels", None) or {}
        if str(labels.get(POD_RESCHEDULING_LABEL, "")).lower() != "on":
            logger.error(
                "Refusing to annotate pod %s: label %s!=on (operator would rebuild the whole instance)",
                pod_name,
                POD_RESCHEDULING_LABEL,
            )
            return False
        return True

    @classmethod
    def wait_gone(cls, k8s_client: Any, pod_ip: str, timeout_sec: int, namespace: str | None = None) -> bool:
        """Poll until the pod is gone from the API server."""
        target_namespace = namespace if namespace is not None else pod_namespace()
        if k8s_client is None or not target_namespace:
            return False
        deadline = time.time() + max(int(timeout_sec), 1)
        while time.time() < deadline:
            if k8s_client.get_pod_name_by_pod_ip(pod_ip, target_namespace) is None:
                logger.info("Pod with IP %s is gone after annotation", pod_ip)
                return True
            time.sleep(1.0)
        logger.error(
            "Pod with IP %s still present after %ss (Terminating? node unreachable?)",
            pod_ip,
            timeout_sec,
        )
        return False
