"""基于对齐人脸光流的候选运动区间，独立于分类结果。"""

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class MotionEvent:
    start_frame: int
    end_frame: int
    start_time: Optional[float]
    end_time: Optional[float]
    peak: float


class MotionEventDetector:
    """按流维护滚动中位数和绝对中位差。帧号从零开始，时间戳单位为秒。"""

    def __init__(self, window=30, warmup=5, min_threshold=0.01):
        if not 1 <= warmup <= window or min_threshold <= 0:
            raise ValueError('无效的运动检测参数')
        self._history = deque(maxlen=window)
        self.warmup = warmup
        self.min_threshold = min_threshold
        self.reset()

    def reset(self):
        self._index = -1
        self._history.clear()
        self.threshold = None
        self.active = None

    def update(self, flow, timestamp=None):
        """每帧调用一次。首帧或丢失人脸时传 None，结束时返回最近一次完整区间。"""
        self._index += 1
        if flow is None:
            self._history.clear()
            self.threshold = None
            self.active = None
            return None

        magnitude = float(np.hypot(flow[0], flow[1]).mean())
        if len(self._history) < self.warmup:
            self._history.append(magnitude)
            return None

        baseline = np.median(self._history)
        spread = np.median(np.abs(np.asarray(self._history) - baseline))
        self.threshold = float(baseline + max(self.min_threshold, 4 * spread))
        self._history.append(magnitude)
        if magnitude > self.threshold:
            start = self.active
            self.active = MotionEvent(
                start.start_frame if start else self._index, self._index,
                start.start_time if start else timestamp, timestamp,
                max(start.peak, magnitude) if start else magnitude,
            )
            return None
        return self.finish()

    def finish(self):
        """视频结束时取出仍在进行的区间。"""
        event = self.active
        self.active = None
        return event
