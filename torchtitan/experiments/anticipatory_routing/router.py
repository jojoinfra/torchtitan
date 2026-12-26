# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Cache only expert IDs. T is the local token count, E experts, K top-k."""

from dataclasses import dataclass

import torch

from torchtitan.config import derive, override
from torchtitan.models.common.moe import TokenChoiceTopKRouter
from torchtitan.models.deepseek_v3.moe import DeepSeekV3Router


# One entry per router in a single microbatch, in model traversal order.
RoutingSlot = dict[str, torch.Tensor]


class RoutingCache:
    """Shared by the routers in one engine. Only one microbatch runs at a time."""

    capture: RoutingSlot | None = None
    replay: RoutingSlot | None = None


class AnticipatoryRouter(DeepSeekV3Router):
    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV3Router.Config):
        pass

    cache: RoutingCache | None = None
    key: str

    def _select_experts(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        cache = self.cache
        if cache is not None and cache.replay is not None:
            # Derive the layout from the current token shard, including under EP.
            ids_TK = torch.empty_like(scores_TE[..., : self.top_k], dtype=torch.long)
            return ids_TK.copy_(cache.replay[self.key])

        ids_TK = super()._select_experts(scores_TE, expert_bias_E, **router_kwargs)
        if cache is not None and cache.capture is not None:
            dtype = torch.int16 if self.num_experts <= 32768 else torch.int32
            cache.capture[self.key] = ids_TK.detach().to(dtype)
        return ids_TK


@override(target=TokenChoiceTopKRouter.Config)
def anticipatory_router(
    config: TokenChoiceTopKRouter.Config,
) -> AnticipatoryRouter.Config:
    # Other selectors may have training side effects, e.g. quantile histograms.
    if type(config) is not DeepSeekV3Router.Config:
        raise ValueError(
            f"AR requires DeepSeekV3Router, got {type(config).__qualname__}"
        )
    return derive(config, AnticipatoryRouter.Config)
