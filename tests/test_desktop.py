"""使用合成画面与模拟引擎，不打开真实摄像头或加载本地权重。"""
import os
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt5.QtWidgets import QApplication
except ImportError:
    QApplication = None

if QApplication is not None:
    from interfaces.desktop import gui_main as gui


@unittest.skipIf(QApplication is None, "PyQt5 未安装")
class TestDesktop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.engine = Mock(ready=False, status_message="未找到模型", labels=["others", "surprise"],
                           model_version="v3", sequence_length=4, model_path="test/model.pth",
                           last_face=None, detector=None,
                           stats=dict(frames=1, predictions=1, latency_ms=20., fps=50.))
        with patch.object(gui, "InferenceEngine", return_value=self.engine):
            self.window = gui.MainWindow()
            self.finish_job()
        self.addCleanup(self.window.close)

    def finish_job(self):
        self.assertTrue(self.window.worker.wait(5000))
        self.app.processEvents()
        self.assertIsNone(self.window.worker)

    def load(self):
        self.engine.ready = True
        self.window._start("switch", "test/model.pth")
        self.finish_job()

    def test_switch_and_static_image(self):
        ui = self.window.ui
        self.assertFalse(ui.pushButton_video.isEnabled())
        self.assertTrue(self.window.switch_action.isEnabled())
        self.load()
        self.assertEqual(ui.labels, self.engine.labels)
        self.engine.switch_model.side_effect = ValueError("权重无效")
        self.window._start("switch", "bad.pth")
        self.finish_job()
        self.assertIn("权重无效", self.window.statusBar().currentMessage())
        self.assertTrue(ui.pushButton_image.isEnabled())

        image = np.zeros((48, 48, 3), dtype=np.uint8)
        self.engine.predict_image.return_value = ("surprise", [.25, .75], (2, 2, 10, 10))
        self.engine.last_face = np.zeros((32, 32), np.float32)
        self.engine.last_landmarks = self.engine.last_flow = self.engine.last_attention = None
        with patch.object(gui.np, "fromfile", return_value=gui.cv2.imencode(".png", image)[1]):
            self.window._start("image", "sample.png")
            self.finish_job()
        self.engine.predict_frame.assert_not_called()
        self.assertIn("静态辅助", ui.result.text())
        self.assertEqual(ui.percent_labels[1].text(), "75.0%")
        self.assertIsNotNone(ui.visual.pixmap())

    def test_stream_end_releases_video(self):
        self.load()
        video = Mock()
        video.get.return_value = 30
        video.read.side_effect = [(True, np.zeros((48, 48, 3), np.uint8)), (False, None)]
        self.engine.create_frame_buffers.return_value = ([], [], [])
        self.engine.predict_frame.return_value = (None, [0, 0], None)
        with patch.object(gui.cv2, "VideoCapture", return_value=video):
            self.window._start("video", "sample.mp4")
            self.finish_job()
        video.release.assert_called_once()
        self.assertIn("未检测到人脸", self.window.ui.result.text())
        self.assertIn("50.0 FPS", self.window.ui.stats.text())
        self.assertFalse(self.window.ui.pushButton_stop.isEnabled())

    def test_camera_stop(self):
        self.load()
        camera = Mock()
        camera.read.return_value = (True, np.zeros((48, 48, 3), np.uint8))
        captured = threading.Event()
        self.engine.create_frame_buffers.return_value = ([], [], [])

        def infer(*args, **kwargs):
            captured.set()
            return "others", [.8, .2], (0, 0, 16, 16)

        self.engine.predict_frame.side_effect = infer
        with patch.object(gui.cv2, "VideoCapture", return_value=camera):
            self.window.run_camera_predict()
            have_frame = captured.wait(3)
            self.window.stop_detection()
            self.finish_job()
        self.assertTrue(have_frame)
        camera.release.assert_called_once()
        self.assertTrue(self.window.ui.pushButton_camera.isEnabled())
