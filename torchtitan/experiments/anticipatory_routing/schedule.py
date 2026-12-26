# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Look ahead by optimizer steps, including every accumulated microbatch."""

import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from torchtitan.components.data.loader import DataloaderExhaustedError
from torchtitan.components.data.types import TrainingMicrobatch

from .detector import LossSpikeDetector
from .router import RoutingSlot


@dataclass(kw_only=True, slots=True)
class AnticipatoryRoutingConfig:
    delay_steps: int = 16
    active_steps: int = 500
    always_on: bool = False
    max_rollbacks: int = 3
    offload_indices_to_cpu: bool = False
    detector: LossSpikeDetector.Config = field(default_factory=LossSpikeDetector.Config)

    def __post_init__(self) -> None:
        if self.delay_steps < 0 or self.active_steps < 1 or self.max_rollbacks < 0:
            raise ValueError(
                "Expected nonnegative AR delay and rollback limit, positive duration"
            )


@dataclass
class StepData:
    captured_at: int
    batches: list[TrainingMicrobatch]
    load_times: list[float]
    slots: list[RoutingSlot]


class AnticipatorySchedule:
    """The queue holds only data that will actually use stale routing."""

    def __init__(self, *, start: int, end: int, delay: int):
        self.start = start
        self.end = end
        self.delay = delay
        self.queue: deque[StepData] = deque()
        self.exhausted = False

    def next_step(
        self,
        completed: int,
        data: Iterator[TrainingMicrobatch],
        count: int,
        capture: Callable[[TrainingMicrobatch], RoutingSlot],
    ) -> StepData:
        # Fill once at theta_start, then capture one step before each update.
        # Stop looking ahead at the window boundary and drain without overreading.
        while not self.exhausted and len(self.queue) < min(
            self.delay + 1, self.end - completed
        ):
            batches = []
            times = []
            try:
                for _ in range(count):
                    begin = time.perf_counter()
                    batches.append(next(data))
                    times.append(time.perf_counter() - begin)
            except StopIteration:
                self.exhausted = True
                break
            slots = [capture(batch) for batch in batches]
            self.queue.append(StepData(completed, batches, times, slots))

        if not self.queue:
            raise DataloaderExhaustedError()
        step = self.queue.popleft()
        lag = completed - step.captured_at
        expected = min(completed - self.start, self.delay)
        if lag != expected:
            raise RuntimeError(f"Routing lag is {lag} updates, expected {expected}")
        return step
