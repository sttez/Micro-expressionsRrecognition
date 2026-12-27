import logging
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from threading import RLock
from time import perf_counter

import cv2
import numpy as np
import torch

from core.config import Config
from core.detector import FaceDetector
from core.motion import MotionEventDetector
from models.maf_bilstm import MAFBiLSTM
from models.microexpression_model import MicroExpressionModel
from preprocessing.features import compute_flow
from preprocessing.dataset import LABELS

logger = logging.getLogger(__name__)



class _Faces(deque):
    """缓存归属于单个视频流，避免多个会话共享光流和特征。"""

    def __init__(self, length):
        super().__init__(maxlen=length)
        self.flows = deque(maxlen=length - 1)
        self.features = deque(maxlen=length)
        self.motion = MotionEventDetector()
        self.last_event = None
        self.generation = None
        self.last_box = None
        self.timestamp = None

    def clear(self):
        super().clear()
        self.flows.clear()
        self.features.clear()
        self.last_box = None
        self.timestamp = None

    def resize(self, length):
        super().__init__(maxlen=length)
        self.flows = deque(maxlen=length - 1)
        self.features = deque(maxlen=length)


class InferenceEngine:
    """统一图片、实时和离线视频推理。"""

    def __init__(self, config=None, model_path=None):
        self.config = config or Config()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.sequence_length = self.config.getint('preprocessing', 'sequence_length', 32)
        self.image_size = self.config.getint('preprocessing', 'image_size', 128)
        self.labels = self.config.get_class_names() or LABELS.copy()
        self.num_classes = len(self.labels)
        self.model = self.model_path = self.model_version = None
        self.preprocessing_config = {}
        self.load_error = None
        self.detector = FaceDetector(self.config)
        self._lock = RLock()
        self.reset()
        try:
            path = model_path if model_path is not None else self.config.get_model_path()
            if not path:
                raise ValueError('未找到已训练模型，请选择有效的权重文件')
            self.switch_model(path)
        except (ValueError, OSError) as exc:
            self.load_error = str(exc)
            logger.warning(self.load_error)

    @property
    def ready(self):
        return self.model is not None

    @property
    def status_message(self):
        return self.load_error or getattr(self.detector, 'error', None) or '模型已就绪'

    def _load_model(self, path):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(checkpoint, Mapping):
            raise ValueError('无效的权重格式')
        if 'model_state_dict' not in checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            checkpoint = {'model_state_dict': checkpoint}
        version = checkpoint.get('model_version', 'v2')
        if version not in ('v2', 'v3'):
            raise ValueError(f'不支持的模型版本 {version}')
        if 'model_version' in checkpoint:
            required = {'class_names', 'image_size', 'sequence_length', 'model_kwargs',
                        'preprocessing_config', 'model_state_dict'}
            missing = required.difference(checkpoint)
            if missing:
                raise ValueError(f'缺少元数据 {sorted(missing)}')

        labels = checkpoint.get('class_names', self.config.get_class_names())
        if (not isinstance(labels, (list, tuple)) or len(labels) < 2
                or any(not isinstance(name, str) or not name.strip() for name in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError('类别名称无效或重复')
        length = checkpoint.get('sequence_length', self.config.getint('preprocessing', 'sequence_length', 32))
        size = checkpoint.get('image_size', self.config.getint('preprocessing', 'image_size', 128))
        if type(length) is not int or length < 2 or type(size) is not int or size < 16:
            raise ValueError('序列长度或图像尺寸无效')
        kwargs = checkpoint.get('model_kwargs', {})
        preprocessing = checkpoint.get('preprocessing_config', {})
        if not isinstance(kwargs, dict) or not isinstance(preprocessing, dict):
            raise ValueError('模型参数或预处理配置无效')
        if 'model_version' in checkpoint and (preprocessing.get('version') != 'aligned-v1'
                                              or preprocessing.get('sampling') not in ('uniform', 'apex', 'fixed')
                                              or not {'sequence_length', 'image_size'} <= preprocessing.keys()):
            raise ValueError('不支持的预处理配置')
        for key, expected in (('sequence_length', length), ('image_size', size), ('num_classes', len(labels))):
            if any(key in params and params[key] != expected for params in (checkpoint, kwargs, preprocessing)):
                raise ValueError(f'{key} 与元数据不一致')
        kwargs = dict(kwargs, num_classes=len(labels), sequence_length=length)
        model_type = MAFBiLSTM if version == 'v3' else MicroExpressionModel
        model = model_type(**kwargs)
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        if any(not torch.isfinite(t).all() for t in model.state_dict().values()):
            raise ValueError('权重含非有限数值')
        return model.eval().to(self.device), version, list(labels), length, size, preprocessing

    def switch_model(self, model_path):
        """校验全部权重和配置后再切换，失败时原模型仍可用。"""
        with self._lock:
            try:
                loaded = self._load_model(model_path)
                path = str(model_path)
            except Exception as exc:
                raise ValueError(f'模型加载失败: {exc}') from exc
            (self.model, self.model_version, self.labels, self.sequence_length,
             self.image_size, self.preprocessing_config) = loaded
            self.model_path = path
            self.detector.image_size = self.image_size
            self.num_classes = len(self.labels)
            self.load_error = None
            self.reset()
            return True

    def create_frame_buffers(self):
        length = self.sequence_length
        return _Faces(length), deque(maxlen=length), deque(maxlen=length)

    def reset(self):
        with self._lock:
            self._generation = object()
            self._buffers = self.create_frame_buffers()
            self._external = None
            self.motion_detector = self._buffers[0].motion
            self.last_event = None
            self._clear_visuals()
            self.stats = dict(frames=0, predictions=0, latency_ms=0., fps=0.)

    def _clear_visuals(self):
        self.last_attention = self.last_face = self.last_landmarks = self.last_flow = None

    def _tensor(self, array):
        return torch.as_tensor(array, dtype=torch.float32, device=self.device).unsqueeze(0)

    def _result(self, outputs, box):
        if self.model_version == 'v3':
            outputs, attention = outputs
            self.last_attention = {name: value[0].cpu().numpy() for name, value in attention.items()}
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
        if not np.isfinite(probs).all():
            raise ValueError('模型输出无效')
        return self.labels[int(probs.argmax())], probs, box

    @torch.no_grad()
    def _infer(self, images_seq, landmarks_seq, flow_seq, face_rect=None):
        inputs = [self._tensor(a) for a in (images_seq, landmarks_seq, flow_seq)]
        if self.model_version == 'v3':
            outputs = self.model(*inputs, return_attention=True)
        else:
            outputs = self.model(*inputs)
        return self._result(outputs, face_rect)

    def predict_image(self, image):
        with self._lock:
            self._clear_visuals()
            if isinstance(image, (str, Path)):
                image = cv2.imread(str(image))
            face, landmarks, box = self.detector.detect(image) if self.ready else (None, None, None)
            if face is None:
                return None, np.zeros(self.num_classes), None
            self.last_face, self.last_landmarks = face, landmarks
            length = self.sequence_length
            images = np.repeat(face[None, None], length, axis=0)
            points = np.repeat(landmarks.reshape(1, -1), length, axis=0)
            flows = np.zeros((length - 1, 2, self.image_size, self.image_size), np.float32)
            self.last_flow = flows[-1]
            return self._infer(images, points, flows, box)

    def predict_frame(self, frame, frame_buffer=None, landmark_buffer=None, gray_buffer=None,
                      timestamp=None):
        """保留三缓冲区接口，也可使用引擎自带的实时窗口。"""
        with self._lock:
            start = perf_counter()
            buffers = (frame_buffer, landmark_buffer, gray_buffer)
            if all(buffer is None for buffer in buffers):
                buffers = self._buffers
            faces, landmarks, grays = buffers
            if isinstance(faces, _Faces):
                window = faces
            else:
                # 兼容由调用方创建的普通 deque，按最新帧身份检测流切换或清空。
                window = self._external
                if not window or not faces or window[-1] is not faces[-1]:
                    window = self._external = _Faces(self.sequence_length)
            if timestamp is not None and window.timestamp is not None:
                gap = timestamp - window.timestamp
                if gap < 0 or gap > 0.75:
                    window.generation = None
            result = self._predict_frame(frame, window, landmarks, grays)
            window.timestamp = timestamp
            if faces is not window:
                if self.last_face is None:
                    faces.clear()
                else:
                    faces.append(self.last_face)
            self.motion_detector = window.motion
            event = window.motion.update(self.last_flow, timestamp)
            if event is not None or self.last_face is None:
                window.last_event = event
            self.last_event = window.last_event
            elapsed = perf_counter() - start
            self.stats['frames'] += 1
            self.stats['predictions'] += int(result[0] is not None)
            self.stats['latency_ms'] = elapsed * 1000
            self.stats['fps'] = 1 / elapsed if elapsed else 0.
            return result

    @torch.no_grad()
    def _predict_frame(self, frame, faces, landmarks, grays):
        self._clear_visuals()
        if faces.generation is not self._generation:
            if faces.maxlen != self.sequence_length:
                faces.resize(self.sequence_length)
                for buffer in (landmarks, grays):
                    if isinstance(buffer, deque):
                        deque.__init__(buffer, maxlen=self.sequence_length)
            faces.clear()
            faces.motion.reset()
            faces.last_event = None
            landmarks.clear()
            grays.clear()
            faces.generation = self._generation
        face, points, box = self.detector.detect(frame) if self.ready else (None, None, None)
        if face is None:
            faces.clear()
            landmarks.clear()
            grays.clear()
            return None, np.zeros(self.num_classes), None

        # Avoid crossing a camera cut or a large jump between detected faces.
        if faces.last_box is not None:
            x, y, w, h = box
            a, b, c, d = faces.last_box
            overlap = max(0, min(x+w,a+c)-max(x,a)) * max(0, min(y+h,b+d)-max(y,b))
            if overlap < 0.25 * max(w*h,c*d):
                faces.clear()
                faces.last_event = None
                landmarks.clear()
                grays.clear()
        faces.last_box = box
        self.last_face, self.last_landmarks = face, points
        if faces:
            self.last_flow = compute_flow(faces[-1], face)
        faces.append(face)
        landmarks.append(points.flatten())
        grays.append(face)
        length = self.sequence_length
        if self.last_flow is not None:
            faces.flows.append(self.last_flow)
        if self.model_version == 'v3':
            flow = self._tensor(self.last_flow) if self.last_flow is not None else None
            features = self.model.encode_frame(self._tensor(face[None]), self._tensor(points.flatten()), flow)
            faces.features.append(features)
        if len(faces) < length:
            return None, np.zeros(self.num_classes), box

        if self.model_version == 'v3':
            outputs = self.model.forward_cached(faces.features, return_attention=True)
            return self._result(outputs, box)
        images = np.stack(faces)[:, None]
        return self._infer(images, np.stack(list(landmarks)[-length:]), np.stack(faces.flows), box)

    def predict_video(self, video_path):
        with self._lock:
            cap = cv2.VideoCapture(str(video_path))
            try:
                if not cap.isOpened() or not self.ready:
                    return [], 0, 0
                fps = cap.get(cv2.CAP_PROP_FPS)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                buffers = self.create_frame_buffers()
                self.last_event = None
                results = []
                index = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    timestamp = index / fps if fps > 0 else None
                    label, probs, box = self.predict_frame(frame, *buffers, timestamp=timestamp)
                    if label is not None:
                        results.append((index, label, probs, box))
                    index += 1
                self.last_event = buffers[0].motion.finish() or self.last_event
                return results, fps, total_frames or index
            finally:
                cap.release()
