"""Local Web callbacks with a synthetic stream and no network or camera."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from interfaces.webapp import gradio_app as web


class DemoEngine:
    ready = True
    preprocessing_config = {'sampling':'uniform'}
    sequence_length = 6
    detector = type('Detector', (), dict(error=None))()
    motion_detector = type('Motion', (), dict(active=None))()
    labels = ['others', 'surprise']
    last_face = None

    def __init__(self):
        self.count = 0

    def predict_frame(self, frame, timestamp=None):
        self.count += 1
        return 'surprise', np.array([.25, .75]), (2,2,24,24)

    predict_image = predict_frame


class WebTests(unittest.TestCase):
    def test_build(self):
        self.assertTrue(web.build_app().get_api_info())

    @patch.object(web, 'InferenceEngine', DemoEngine)
    def test_camera_sessions_and_image(self):
        rgb = np.zeros((48,64,3), np.uint8)
        state = web.analyze(rgb)[-1]
        self.assertEqual(web.analyze(rgb, state)[-1][0].count, 2)
        self.assertEqual(web.analyze(rgb)[-1][0].count, 1)
        self.assertIn('静态', web.static_result(rgb)[0])

    @patch.object(web, 'InferenceEngine', DemoEngine)
    def test_video_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = str(Path(tmp)/'test.avi')
            writer = cv2.VideoWriter(source, cv2.VideoWriter_fourcc(*'MJPG'), 25, (64,48))
            self.assertTrue(writer.isOpened())
            for i in range(4):
                writer.write(np.full((48,64,3), i*30, np.uint8))
            writer.release()
            self.assertEqual(web.clip_result(source, -1)[1]['惊讶'], .75)
            with patch.object(web.tempfile, 'mkdtemp', return_value=tmp):
                _, video, report = web.video_result(source)
            self.assertGreater(Path(video).stat().st_size, 0)
            with open(report, encoding='utf-8-sig') as stream:
                rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows),4)
                self.assertEqual(rows[-1]['surprise'], '0.75')
