"""Synthetic frames only. No external weights or images required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from core.inference import InferenceEngine
from interfaces.insights import render
from preprocessing.dataset import EventDataset, load_manifest
from preprocessing.features import mirror
from preprocessing.prepare import build, select_frames
from training.train_v3 import main


class FakeDetector:
    error = None
    use_dlib = True

    def __init__(self, *args, **kwargs):
        pass

    def detect(self, frame):
        return frame[:, :, 0].astype('float32') / 255, np.full((68, 2), .5, 'float32'), (0, 0, 16, 16)


class PipelineTests(unittest.TestCase):
    def test_bounds(self):
        for mode in ('uniform', 'apex', 'fixed'):
            ids = select_frames([12, 9, 1, 2, 10], 2, 9, 10, 8, mode)
            self.assertEqual((ids[0], ids[-1], len(ids)), (2, 10, 8))
            self.assertTrue(np.all(np.diff(ids) >= 0))

    def test_mirror(self):
        rng = np.random.default_rng(17)
        items = [rng.random(shape) for shape in [(3,16,16), (3,68,2), (2,2,16,16)]]
        flipped = mirror(*items)
        np.testing.assert_allclose(flipped[2][:,0], -items[2][:,0,:,::-1])
        for original, result in zip(items, mirror(*flipped)):
            np.testing.assert_allclose(original, result)

    @patch('core.inference.FaceDetector', FakeDetector)
    def test_synthetic_loso_to_inference(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for i, label in enumerate(('disgust', 'surprise', 'happiness'), 1):
                folder = root / f'sub{i:02d}' / 'clip'
                folder.mkdir(parents=True)
                for j in (1, 2, 10):
                    frame = np.zeros((16, 16, 3), np.uint8)
                    frame[2:6, j:j+3] = 200
                    (folder / f'img{j}.png').write_bytes(cv2.imencode('.png',frame)[1].tobytes())
                rows.append(dict(Subject=i, Filename='clip', OnsetFrame=1, ApexFrame=2,
                                 OffsetFrame=10, **{'Estimated Emotion':label}))
            cfg = dict(version='aligned-v1', sampling='uniform', sequence_length=3, image_size=16)
            build(rows, root, root/'cache', FakeDetector(), cfg, launcher=True)
            manifest = root/'cache'/'manifest.jsonl'
            records = load_manifest(manifest)
            self.assertEqual(len(records), 3)
            data = EventDataset(records, sequence_length=3, image_size=16)
            self.assertEqual(tuple(data[0][2].shape), (2, 2, 16, 16))
            output = root/'run'
            main(['--manifest', str(manifest), '--output', str(output), '--epochs', '1', '--device','cpu'])
            self.assertEqual(len((output/'per_class.csv').read_text().splitlines()), 6)
            engine = InferenceEngine(model_path=output/'fold_01'/'best_model.pth')
            self.assertTrue(engine.ready, engine.status_message)
            for _ in range(3):
                label, probs, box = engine.predict_frame(frame)
            self.assertIn(label, engine.labels)
            self.assertAlmostEqual(float(probs.sum()), 1., places=5)
            self.assertIsNotNone(box)
            self.assertEqual(render(engine)[0].shape, (210, 480, 3))
