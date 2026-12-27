import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FaceDetector:
    """用 dlib 68 点定位双眼，对人脸和关键点应用同一相似变换。"""

    def __init__(self, config, image_size=None):
        self.image_size = image_size or config.getint('preprocessing', 'image_size', 128)
        self.predictor_path = config.path('paths', 'predictor_path')
        self._dlib_detector = None
        self._dlib_predictor = None
        self.error = None
        try:
            import dlib
            self._dlib_detector = dlib.get_frontal_face_detector()
            self._dlib_predictor = dlib.shape_predictor(self.predictor_path)
        except (ImportError, OSError, RuntimeError) as exc:
            self.error = f'无法加载 dlib 68 点模型: {exc}'
            logger.warning(self.error)

    @property
    def use_dlib(self):
        return self._dlib_predictor is not None

    def _faces(self, frame):
        if self._dlib_detector is None or frame is None or not frame.size:
            return None, []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if gray.ndim != 2 or gray.dtype != np.uint8:
            return None, []
        gray = np.ascontiguousarray(gray)
        return gray, self._dlib_detector(gray, 0)

    @staticmethod
    def _box(rect, gray):
        height, width = gray.shape
        x = max(0, rect.left())
        y = max(0, rect.top())
        return x, y, min(width, rect.right() + 1) - x, min(height, rect.bottom() + 1) - y

    def detect_faces(self, frame):
        try:
            gray, faces = self._faces(frame)
            return [self._box(rect, gray) for rect in faces]
        except (cv2.error, RuntimeError, ValueError, TypeError):
            return []

    def detect(self, frame):
        """返回对齐灰度图、相对坐标 (68, 2) 和原图 xywh。失败时返回三个 None。"""
        missing = (None, None, None)
        if not self.use_dlib:
            return missing
        try:
            gray, faces = self._faces(frame)
            if not faces:
                return missing
            rect = max(faces, key=lambda r: r.width() * r.height())
            box = self._box(rect, gray)
            if min(box[2:]) <= 0:
                return missing
            shape = self._dlib_predictor(gray, rect)
            if shape.num_parts != 68:
                return missing
            points = np.array([(p.x, p.y) for p in shape.parts()], dtype=np.float32)
            left = points[36:42].mean(axis=0)
            right = points[42:48].mean(axis=0)
            dx, dy = right - left
            distance = np.hypot(dx, dy)
            if distance < 1:
                return missing

            size = self.image_size
            angle = np.degrees(np.arctan2(dy, dx))
            transform = cv2.getRotationMatrix2D(tuple(map(float, left)), angle, 0.36 * size / distance)
            transform[:, 2] += np.array([0.32, 0.38]) * size - left
            face = cv2.warpAffine(gray, transform, (size, size), borderMode=cv2.BORDER_REPLICATE)
            aligned = points @ transform[:, :2].T + transform[:, 2]
            landmarks = np.clip(aligned / size, 0, 1).astype(np.float32)
            return face.astype(np.float32) / 255.0, landmarks, box
        except (cv2.error, RuntimeError, ValueError, TypeError) as exc:
            logger.warning('人脸检测失败: %s', exc)
            return missing
