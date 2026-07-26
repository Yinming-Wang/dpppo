from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

from dpppo.monitoring.gpu import GpuMemoryTracker
from dpppo.monitoring.logger import JsonlMetricsLogger
from dpppo.monitoring.runtime import StageTimer, ThroughputMeter


class RunMonitor:
    def __init__(
        self,
        output_dir: str | Path,
        metrics_dir: str = "metrics",
        log_gpu_memory: bool = True,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.output_dir = Path(output_dir)
        self.metrics_dir = self.output_dir / metrics_dir
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.log_gpu_memory = log_gpu_memory
        self.gpu = GpuMemoryTracker() if log_gpu_memory else GpuMemoryTracker(devices=[])
        self.timer = StageTimer(clock=clock)
        self.throughput = ThroughputMeter(clock=clock)
        self.logger = JsonlMetricsLogger(self.metrics_dir / "runtime_stats.jsonl")
        self.summaries: list[Dict[str, Any]] = []

    def start_stage(self, stage: str) -> None:
        self.gpu.reset_peak()
        self.timer.start(stage)
        self.throughput.reset()
        self.logger.log({"event": "stage_start", "stage": stage, "gpu": self._gpu_snapshot()})

    def log_step(
        self,
        stage: str,
        step: int,
        metrics: Optional[Mapping[str, Any]] = None,
        samples: int = 0,
        tokens: int = 0,
    ) -> None:
        event: Dict[str, Any] = {
            "event": "step",
            "stage": stage,
            "step": step,
            "throughput": self.throughput.update(items=samples, tokens=tokens),
            "gpu": self._gpu_snapshot(),
        }
        if metrics:
            event["metrics"] = dict(metrics)
        self.logger.log(event)

    def stop_stage(self, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        summary = dict(self.timer.stop())
        summary["event"] = "stage_end"
        summary["gpu_peak"] = self.gpu.peak_snapshot()
        if extra:
            summary.update(extra)
        self.summaries.append(summary)
        self.logger.log(summary)
        self._write_summary()
        return summary

    def close(self) -> None:
        self._write_summary()
        self.logger.close()

    def _gpu_snapshot(self) -> Dict[str, Any]:
        return self.gpu.snapshot() if self.log_gpu_memory else {}

    def _write_summary(self) -> None:
        summary_path = self.metrics_dir / "runtime_summary.json"
        summary_path.write_text(json.dumps(self.summaries, indent=2, sort_keys=True), encoding="utf-8")


class NullRunMonitor:
    def start_stage(self, stage: str) -> None:
        del stage

    def log_step(
        self,
        stage: str,
        step: int,
        metrics: Optional[Mapping[str, Any]] = None,
        samples: int = 0,
        tokens: int = 0,
    ) -> None:
        del stage, step, metrics, samples, tokens

    def stop_stage(self, extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        return dict(extra or {})

    def close(self) -> None:
        return None
