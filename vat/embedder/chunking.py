"""Frame-exact work planning; subtitles remain on the source clock."""

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, List


@dataclass(frozen=True)
class ChunkWindow:
    index: int
    gpu_id: int
    start_frame: int
    end_frame: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def plan_chunk_windows(frame_count: int, fps: float | Fraction, gpu_ids: Iterable[int]) -> List[ChunkWindow]:
    """Partition actual source frames into contiguous half-open windows.

    Repeated GPU ids represent multiple workers on the same card. Container
    duration is not used: audio tails and rounding do not change video frames.
    """
    gpu_list = list(gpu_ids)
    if frame_count <= 0:
        raise ValueError("frame_count 必须大于 0")
    if not gpu_list:
        raise ValueError("至少需要一张 GPU")
    fps_value = float(fps)
    if fps_value <= 0:
        raise ValueError("fps 必须大于 0")

    count = min(len(gpu_list), frame_count)
    windows: List[ChunkWindow] = []
    for index, gpu_id in enumerate(gpu_list[:count]):
        start_frame = (frame_count * index) // count
        end_frame = (frame_count * (index + 1)) // count
        if end_frame <= start_frame:
            continue
        windows.append(
            ChunkWindow(
                index=index,
                gpu_id=gpu_id,
                start_frame=start_frame,
                end_frame=end_frame,
                start=start_frame / fps_value,
                end=end_frame / fps_value,
            )
        )
    return windows
