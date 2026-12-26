# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from unittest.mock import Mock

import pytest
import torch

from torchtitan.components.data.loader import DataloaderExhaustedError
from torchtitan.components.data.types import TrainingMicrobatch
from torchtitan.experiments.anticipatory_routing.detector import LossSpikeDetector
from torchtitan.experiments.anticipatory_routing.router import (
    anticipatory_router,
    RoutingCache,
)
from torchtitan.experiments.anticipatory_routing.schedule import AnticipatorySchedule
from torchtitan.models.common.activation import Sigmoid
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.moe import QuantileBalancedTopKRouter
from torchtitan.models.deepseek_v3.moe import DeepSeekV3Router


def test_replay_uses_old_experts_and_current_gate_gradients():
    config = DeepSeekV3Router.Config(
        num_experts=4,
        top_k=2,
        num_expert_groups=2,
        num_limited_groups=1,
        score_func=Sigmoid.Config(),
        gate=HiMidLoLinear.Config(in_features=4, out_features=4),
    )
    router = anticipatory_router(config).build()
    router.key = "router"
    router.cache = cache = RoutingCache()
    x = torch.eye(4)
    cache.capture = {}
    with torch.no_grad():
        router.gate.weight.copy_(torch.arange(16).view(4, 4) / 8)
        _, ids, _ = router.eval()(x)
        router.gate.weight.neg_()
        assert not torch.equal(ids, router.gate(x).topk(2).indices)

    cache.replay, cache.capture = cache.capture, None
    weights, replayed, _ = router.train()(x)
    assert torch.equal(replayed, ids)
    ref = router.gate.weight.detach().clone().requires_grad_()
    expected = (x @ ref.T).sigmoid().gather(-1, ids)
    weights.sum().backward()
    expected.sum().backward()
    assert torch.equal(weights, expected)
    assert torch.equal(router.gate.weight.grad, ref.grad)


def test_reject_quantile_before_skipping_histogram_update():
    config = QuantileBalancedTopKRouter.Config(
        num_experts=4,
        top_k=2,
        num_bins=16,
        score_func=Sigmoid.Config(),
        gate=HiMidLoLinear.Config(in_features=4, out_features=4),
    )
    with pytest.raises(ValueError, match="DeepSeekV3Router"):
        anticipatory_router(config)


def _batches(count):
    return (Mock(spec=TrainingMicrobatch, labels=torch.tensor(i)) for i in range(count))


@pytest.mark.parametrize("delay", [0, 2, 10])
def test_bounded_lookahead(delay):
    schedule = AnticipatorySchedule(start=4, end=9, delay=delay)
    data = _batches(20)
    for completed in range(4, 9):
        step = schedule.next_step(completed, data, 2, lambda mb: {"layer": mb.labels})
        assert completed - step.captured_at == min(delay, completed - 4)
        labels = [mb.labels.item() for mb in step.batches]
        assert labels == [2 * (completed - 4), 2 * (completed - 4) + 1]
        assert [slot["layer"].item() for slot in step.slots] == labels
    assert not schedule.queue
    assert next(data).labels.item() == 10


def test_reject_short_lag_in_steady_state():
    schedule = AnticipatorySchedule(start=0, end=5, delay=2)
    data = _batches(5)
    for completed in range(2):
        schedule.next_step(completed, data, 1, lambda mb: {})
    schedule.queue[0].captured_at = 1
    with pytest.raises(RuntimeError, match="lag is 1 updates, expected 2"):
        schedule.next_step(2, data, 1, lambda mb: {})


def test_early_exhaustion_preserves_complete_steps():
    schedule = AnticipatorySchedule(start=0, end=10, delay=4)
    data = _batches(5)

    def take(completed):
        return schedule.next_step(completed, data, 2, lambda mb: {})

    assert [mb.labels.item() for mb in take(0).batches] == [0, 1]
    assert [mb.labels.item() for mb in take(1).batches] == [2, 3]
    with pytest.raises(DataloaderExhaustedError):
        take(2)


def test_detect_onset_and_keep_cooldown_across_rewind():
    detector = LossSpikeDetector.Config(warmup_steps=3, cooldown_steps=10).build()
    for step, loss in enumerate([1.0, 1.01, 1.0, 1.005], 1):
        assert detector.observe(step, loss) is None
    assert detector.observe(5, 2.0) == 4
    detector.reset()
    for step, loss in enumerate([1.0, 1.01, 1.0, 2.0], 4):
        assert detector.observe(step, loss) is None
