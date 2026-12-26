# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Keep abandoned checkpoints out of automatic resume and future rollbacks."""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

import torch.distributed as dist

from torchtitan.components.checkpointer import BaseCheckpointManager


_T = TypeVar("_T")


def _rank_zero(fn: Callable[[], _T]) -> _T:
    # Every rank must agree before entering a collective DCP load, even when
    # directory listings differ or the coordinator failed to write the marker.
    if not dist.is_initialized():
        return fn()
    result: list[Any] = [None]
    if dist.get_rank() == 0:
        try:
            result[0] = fn()
        except Exception as exc:
            result[0] = RuntimeError(f"AR checkpoint selection failed: {exc}")
    dist.broadcast_object_list(result, src=0)
    if isinstance(result[0], Exception):
        raise result[0]
    return result[0]


@dataclass(frozen=True)
class Recovery:
    attempt: int
    target: int
    trigger: int
    end: int
    delay: int


class RecoveryLog:
    """Publish a new trajectory before rewinding. Never edit the previous one."""

    def __init__(self, manager: BaseCheckpointManager):
        self.manager = manager
        self.root = Path(manager.folder)
        self.marker = self.root / "ar-recovery.json"
        self.attempt = 0

    def _folder(self, attempt: int) -> str:
        return str(self.root / f"ar-{attempt}" if attempt else self.root)

    def resume(self, requested: int) -> tuple[Recovery | None, int | None, bool]:
        """Return the recovery to replay, if any, and the last trigger step."""

        def select():
            if not self.marker.exists():
                return None, requested
            record = Recovery(**json.loads(self.marker.read_text()))
            if requested == 0:
                raise ValueError("Cannot load a seed checkpoint after an AR rollback")
            latest = self.manager._find_load_step(folder=self._folder(record.attempt))
            if latest <= 0 and requested not in (-1, record.target):
                raise ValueError(f"Pending AR recovery requires step {record.target}")
            return record, latest if requested == -1 or latest <= 0 else requested

        record, step = _rank_zero(select)
        if record is None:
            return None, None, self.manager.load(step=step)
        self.attempt = record.attempt
        if step <= 0:
            self._rewind(record)
            return record, record.trigger, True
        self.manager.folder = self._folder(record.attempt)
        self.manager.load(step=step)
        return None, record.trigger, True

    def begin(
        self, *, onset: int, trigger: int, duration: int, delay: int
    ) -> Recovery | None:
        self.manager.maybe_wait_for_staging()
        self.manager.maybe_wait_for_saving()

        def publish():
            target = self.manager._find_load_step(max_step=onset - 1)
            if target <= 0:  # Step zero only contains model weights.
                return None
            record = Recovery(
                self.attempt + 1, target, trigger, target + duration, delay
            )
            tmp = self.marker.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(record)))
            tmp.replace(self.marker)
            return record

        record = _rank_zero(publish)
        if record is not None:
            self.attempt = record.attempt
            self._rewind(record)
        return record

    def _rewind(self, record: Recovery) -> None:
        self.manager.folder = self._folder(record.attempt - 1)
        self.manager.load(step=record.target)
        self.manager.folder = self._folder(record.attempt)
