"""视觉接口独立于听觉、模型和执行器。"""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class PlanarObservation:
    label: str
    pixel_xy: tuple[float, float]
    base_xy_mm: tuple[float, float]
    calibration_id: str
    captured_monotonic_s: float


class PlanarVision(Protocol):
    def observe(self) -> list[PlanarObservation]: ...
