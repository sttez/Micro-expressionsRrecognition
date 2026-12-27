import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from core.detector import FaceDetector
from core.inference import InferenceEngine, compute_flow
from core.motion import MotionEventDetector
from models.maf_bilstm import MAFBiLSTM
from models.microexpression_model import MicroExpressionModel


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'best_model.pth'
        self.kwargs = dict(num_classes=2, sequence_length=3)
        self.checkpoint = dict(
            model_version='v3', class_names=['others', 'surprise'],
            sequence_length=3, image_size=16, model_kwargs=self.kwargs,
            preprocessing_config=dict(sequence_length=3, image_size=16,
                                      version='aligned-v1', sampling='uniform'),
            model_state_dict=MAFBiLSTM(**self.kwargs).state_dict(),
        )
        torch.save(self.checkpoint, self.path)
        detector = patch('core.inference.FaceDetector').start()
        self.addCleanup(patch.stopall)
        detector.return_value.error = None
        detector.return_value.detect.side_effect = self.detect
        self.engine = InferenceEngine(model_path=self.path)
        self.assertTrue(self.engine.ready, self.engine.load_error)

    @staticmethod
    def detect(frame):
        if frame is None:
            return None, None, None
        return frame, np.full((68, 2), 0.5, np.float32), (4, 3, 15, 16)

    def test_failed_load_and_atomic_switch(self):
        missing = InferenceEngine(model_path=self.path.with_suffix('.missing'))
        self.assertFalse(missing.ready)
        self.assertTrue(missing.status_message)
        self.assertIsNone(missing.predict_image(np.zeros((16, 16), np.float32))[0])
        model = self.engine.model
        for update in (dict(model_version='future'), dict(class_names=['a', 'a']),
                       dict(image_size=32), dict(model_state_dict={})):
            torch.save(dict(self.checkpoint, **update), self.path)
            with self.assertRaises(ValueError):
                self.engine.switch_model(self.path)
            self.assertIs(self.engine.model, model)
        self.assertEqual(self.engine.labels, ['others', 'surprise'])

    def test_cache_reset_and_video_parity(self):
        frames = list(np.random.default_rng(2).random((6, 16, 16), dtype=np.float32))
        buffers = self.engine.create_frame_buffers()
        with patch('core.inference.compute_flow', wraps=compute_flow) as flow:
            results = [self.engine.predict_frame(f, *buffers) for f in frames]
            self.assertEqual(flow.call_count, 5)
        self.assertEqual(self.engine.stats['predictions'], 4)
        self.assertEqual(self.engine.last_attention['modalities'].shape, (3, 3))
        self.assertEqual(self.engine.last_attention['temporal'].shape, (3,))
        self.assertEqual(self.engine.last_attention['spatial'].shape[0], 3)
        self.assertEqual(results[-1][2], (4, 3, 15, 16))
        self.assertEqual(results[-1][0], self.engine.labels[results[-1][1].argmax()])
        self.engine.predict_frame(None, *buffers)
        self.assertFalse(any(buffers))
        self.assertIsNone(self.engine.last_attention)
        self.assertIsNone(self.engine.predict_frame(frames[-1], *buffers)[0])
        with patch('core.inference.cv2.VideoCapture') as capture:
            cap = capture.return_value
            cap.get.side_effect = [24, 6]
            cap.read.side_effect = [(True, f) for f in frames] + [(False, None)]
            video, fps, count = self.engine.predict_video('synthetic')
            cap.release.assert_called_once()
        self.assertEqual((fps, count), (24, 6))
        self.assertEqual([r[0] for r in video], [2, 3, 4, 5])
        for prediction, result in zip(video, results[2:]):
            np.testing.assert_allclose(prediction[2], result[1])

    def test_timestamp_and_box_discontinuity(self):
        face = np.zeros((16,16), np.float32)
        buffers = self.engine.create_frame_buffers()
        for t in (0, .1, 2.):
            self.engine.predict_frame(face, *buffers, timestamp=t)
        self.assertEqual(len(buffers[0]), 1)
        self.engine.detector.detect.side_effect = None
        self.engine.detector.detect.return_value = (face, np.zeros((68,2),np.float32), (400,300,20,20))
        self.engine.predict_frame(face, *buffers, timestamp=2.1)
        self.assertEqual(len(buffers[0]), 1)
        self.assertIsNone(self.engine.last_flow)

    def test_switch_to_v2_and_image_box(self):
        state = MicroExpressionModel(**self.kwargs).state_dict()
        torch.save(dict(self.checkpoint, model_version='v2', model_state_dict=state), self.path)
        buffers = self.engine.create_frame_buffers()
        face = np.zeros((16, 16), np.float32)
        self.engine.predict_frame(face, *buffers)
        self.engine.switch_model(self.path)
        label, probs, box = self.engine.predict_image(face)
        self.assertEqual(label, self.engine.labels[probs.argmax()])
        self.assertEqual(box, (4, 3, 15, 16))
        self.assertIsNone(self.engine.last_attention)
        for _ in range(3):
            result = self.engine.predict_frame(face, *buffers)
        np.testing.assert_allclose(result[1], probs)

    def test_legacy_buffers_and_changed_window(self):
        face = np.zeros((16, 16), np.float32)
        plain = [deque(maxlen=3) for _ in range(3)]
        with patch('core.inference.compute_flow', wraps=compute_flow) as flow:
            for _ in range(5):
                self.engine.predict_frame(face, *plain)
            self.assertEqual(flow.call_count, 4)
        buffers = self.engine.create_frame_buffers()
        self.engine.predict_frame(face, *buffers)
        kwargs = dict(num_classes=2, sequence_length=4)
        torch.save(dict(self.checkpoint, model_version='v2', model_kwargs=kwargs,
                        model_state_dict=MicroExpressionModel(**kwargs).state_dict(),
                        sequence_length=4, preprocessing_config=dict(
                            self.checkpoint['preprocessing_config'], sequence_length=4)), self.path)
        self.engine.switch_model(self.path)
        for _ in range(3):
            self.assertIsNone(self.engine.predict_frame(face, *buffers)[0])
        self.assertIsNotNone(self.engine.predict_frame(face, *buffers)[0])


class DetectorTests(unittest.TestCase):
    def test_alignment_and_missing_predictor(self):
        config = Mock()
        config.path.return_value = 'missing-predictor.dat'
        detector = FaceDetector(config, image_size=32)
        frame = np.full((80, 100, 3), 128, np.uint8)
        self.assertEqual(detector.detect(frame), (None, None, None))
        rect = Mock()
        rect.left.return_value, rect.top.return_value = 10, 15
        rect.right.return_value, rect.bottom.return_value = 69, 74
        rect.width.return_value = rect.height.return_value = 60
        detector._dlib_detector = Mock(return_value=[rect])
        shape = Mock(num_parts=68)
        shape.parts.return_value = ([Mock(x=40, y=45)] * 36 + [Mock(x=30, y=30)] * 6
                                    + [Mock(x=50, y=40)] * 6 + [Mock(x=40, y=45)] * 20)
        detector._dlib_predictor = Mock(return_value=shape)
        face, points, box = detector.detect(frame)
        self.assertEqual(box, (10, 15, 60, 60))
        self.assertEqual(face.shape, (32, 32))
        self.assertEqual(face.dtype, np.float32)
        np.testing.assert_allclose(face, 128 / 255)
        np.testing.assert_allclose(points[[36, 42]], [[.32, .38], [.68, .38]], atol=1e-6)


class MotionTests(unittest.TestCase):
    def test_adaptive_event_and_face_loss(self):
        detector = MotionEventDetector(warmup=3)
        quiet = np.zeros((2, 16, 16), np.float32)
        moving = np.full_like(quiet, 0.1)
        for _ in range(3):
            self.assertIsNone(detector.update(quiet))
        detector.update(moving, 0.3)
        detector.update(moving, 0.4)
        event = detector.update(quiet, 0.5)
        self.assertEqual((event.start_frame, event.end_frame), (3, 4))
        self.assertEqual((event.start_time, event.end_time), (0.3, 0.4))
        detector.update(moving)
        self.assertIsNotNone(detector.active)
        detector.update(None)
        self.assertIsNone(detector.active)
        self.assertIsNone(detector.threshold)
        for _ in range(4):
            self.assertIsNone(detector.update(moving))
        self.assertGreater(detector.threshold, event.peak)
