# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Iterable

from torch import nn

from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.models.common.moe import QuantileBalancer, TokenChoiceTopKRouter


def discard_forward_stats(model_parts: Iterable[nn.Module]) -> None:
    """Clear per-attempt statistics when the optimizer pre-hooks are skipped."""
    for part in model_parts:
        for module in part.modules():
            if isinstance(module, TokenChoiceTopKRouter):
                module.tokens_per_expert_E.zero_()
            elif isinstance(module, QuantileBalancer):
                module.required_bias_histogram_EB.zero_()
            elif isinstance(module, AuxLoss):
                module._reset_accumulators()
