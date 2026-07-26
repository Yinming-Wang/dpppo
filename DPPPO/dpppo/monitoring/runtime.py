from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional


Clock = Callable[[], float]


@dataclass
class StageTimer:
    clock: Clock = time.perf_counter
    _stage: Optional[str] = field(default=None, init=False)
    _start: Optional[float] = field(default=None, init=False)

    def start(self, stage: str) -> None:
        self._stage = stage
        self._start = self.clock()

    def stop(self) -> Dict[str, float | str]:
        if self._stage is None or self._start is None:
            raise RuntimeError("timer has not been started")
        finished_at = self.clock()
        summary = {
            "stage": self._stage,
            "duration_seconds": finished_at - self._start,
        }
        self._stage = None
        self._start = None
        return summary


@dataclass
class ThroughputMeter:
    clock: Clock = time.perf_counter
    _start: float = field(default_factory=time.perf_counter)
    _items: int = 0
    _tokens: int = 0

    def reset(self) -> None:
        self._start = self.clock()
        self._items = 0
        self._tokens = 0

    def update(self, items: int = 0, tokens: int = 0) -> Dict[str, float]:
        self._items += items
        self._tokens += tokens
        elapsed = max(self.clock() - self._start, 1e-8)
        return {
            "elapsed_seconds": elapsed,
            "samples_per_second": self._items / elapsed,
            "tokens_per_second": self._tokens / elapsed if self._tokens else 0.0,
        }

