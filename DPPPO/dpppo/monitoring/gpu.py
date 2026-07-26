from __future__ import annotations

from typing import Dict, Iterable, Optional

import torch


class GpuMemoryTracker:
    def __init__(self, devices: Optional[Iterable[int]] = None):
        if devices is None:
            self.devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        else:
            self.devices = list(devices)

    def reset_peak(self) -> None:
        for device in self.devices:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)

    def snapshot(self) -> Dict[str, Dict[str, float]]:
        if not self.devices or not torch.cuda.is_available():
            return {}
        return {f"cuda:{device}": self._device_snapshot(device) for device in self.devices}

    def peak_snapshot(self) -> Dict[str, Dict[str, float]]:
        if not self.devices or not torch.cuda.is_available():
            return {}
        result: Dict[str, Dict[str, float]] = {}
        for device in self.devices:
            result[f"cuda:{device}"] = {
                "max_allocated_mb": _to_mb(torch.cuda.max_memory_allocated(device)),
                "max_reserved_mb": _to_mb(torch.cuda.max_memory_reserved(device)),
            }
        return result

    def _device_snapshot(self, device: int) -> Dict[str, float]:
        return {
            "allocated_mb": _to_mb(torch.cuda.memory_allocated(device)),
            "reserved_mb": _to_mb(torch.cuda.memory_reserved(device)),
            "max_allocated_mb": _to_mb(torch.cuda.max_memory_allocated(device)),
            "max_reserved_mb": _to_mb(torch.cuda.max_memory_reserved(device)),
        }


def _to_mb(num_bytes: int) -> float:
    return round(float(num_bytes) / (1024.0 * 1024.0), 4)

