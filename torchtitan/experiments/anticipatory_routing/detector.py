# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Detect sustained positive residuals from a declining loss curve."""

import math
from collections import deque
from dataclasses import dataclass

from torchtitan.config import Configurable


class LossSpikeDetector(Configurable):
    """Holt level/trend prediction with an exponentially weighted noise estimate."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        warmup_steps: int = 100  # Number of observations, excluding skipped steps.
        check_every: int = 1
        z_threshold: float = 6.0
        onset_z_threshold: float = 2.0
        onset_lookback: int = 64
        cooldown_steps: int = 500
        level_decay: float = 0.97
        trend_decay: float = 0.9

        def __post_init__(self) -> None:
            if not 0 < self.onset_z_threshold <= self.z_threshold:
                raise ValueError("Expected 0 < onset_z_threshold <= z_threshold")
            if not (0 < self.level_decay < 1 and 0 <= self.trend_decay < 1):
                raise ValueError("Invalid level or trend decay")
            if self.warmup_steps < 2 or self.check_every < 1:
                raise ValueError("Expected warmup_steps >= 2 and check_every >= 1")
            if self.onset_lookback < 1 or self.cooldown_steps < 0:
                raise ValueError("Invalid onset lookback or cooldown")

    def __init__(self, config: Config):
        self.config = config
        self.last_trigger = -config.cooldown_steps - 1
        self._excursion: deque[int] = deque(maxlen=config.onset_lookback)
        self.reset()

    def reset(self) -> None:
        """Discard observations from the old trajectory but keep the cooldown."""
        self._level = self._trend = self._variance = 0.0
        self._count = 0
        self._excursion.clear()

    def observe(self, step: int, loss: float) -> int | None:
        """Return the first elevated observation leading up to a spike."""
        if not math.isfinite(loss):
            return None  # Optim handles non-finite values.
        if not self._count:
            self._level = loss
            self._count = 1
            return None

        cfg = self.config
        residual = loss - (self._level + self._trend)
        if self._count >= cfg.warmup_steps:
            z = residual / (math.sqrt(self._variance) + 1e-12)
            if z > cfg.onset_z_threshold:
                frozen = len(self._excursion) < cfg.onset_lookback
                self._excursion.append(step)
                if (
                    z > cfg.z_threshold
                    and step - self.last_trigger > cfg.cooldown_steps
                ):
                    self.last_trigger = step
                    return self._excursion[0]
                # Do not train the predictor on the spike itself. A sustained
                # change beyond the lookback eventually becomes the new level.
                if frozen:
                    return None

        self._excursion.clear()
        delta = (1 - cfg.level_decay) * residual
        self._level += self._trend + delta
        self._trend += (1 - cfg.trend_decay) * delta
        self._variance = cfg.level_decay * (self._variance + delta * residual)
        self._count += 1
        return None
