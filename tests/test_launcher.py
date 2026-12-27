"""Exercise the two launcher actions without a physical display or the original dataset."""
import queue
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from main import MicroExpressionApp
from preprocessing.prepare import annotation_file, build


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        app = MicroExpressionApp.__new__(MicroExpressionApp)
        app.cache_root = self.root / 'cache_v3'
        app.train_btn = Mock()
        app.launch_task = Mock()
        app.log = Mock()
        app.set_status = Mock()
        app.enable_buttons = Mock()
        app.message_queue = queue.Queue()
        app.root = Mock()
        app.progress = {}
        self.app = app

    def test_bundled_workbook(self):
        raw = self.root / 'CASME2-RAW'
        raw.mkdir()
        (raw / 'CASME2-ObjectiveClasses.xlsx').touch()
        old = self.root / 'CASME2-coding-20140508.xlsx'
        with self.assertRaises(ValueError):
            annotation_file(raw, old)
        old.touch()
        self.assertEqual(annotation_file(raw, old), old)
        bundled = raw / old.name
        bundled.touch()
        self.assertEqual(annotation_file(raw, old), bundled)

    def test_prepare_train_and_retry(self):
        app = self.app
        app.run_training()
        app.launch_task.assert_not_called()
        app.run_data_preparation()
        args = app.launch_task.call_args.args
        self.assertEqual(args[0], 'preprocessing.prepare')
        self.assertIn('--launcher', args)
        output = Path(args[-1])
        output.mkdir(parents=True)
        manifest = output / 'manifest.jsonl'
        manifest.write_text('completed')
        app.message_queue.put(('preprocessing.prepare', 0))
        app.check_queue()
        self.assertEqual(app.progress['value'], 100)
        app.train_btn.config.assert_called_with(state='normal')
        incomplete = app.cache_root / 'run_999999'
        incomplete.mkdir()
        (incomplete / 'manifest.incomplete').touch()
        app.message_queue.put(('preprocessing.prepare', 1))
        app.check_queue()
        app.run_training()
        args = app.launch_task.call_args.args
        self.assertEqual(args[0], 'training.train_v3')
        self.assertEqual(args[args.index('--manifest')+1], str(manifest))

    @patch('preprocessing.prepare.extract', return_value={})
    def test_insufficient_subjects_do_not_publish(self, extract):
        row = dict(Subject=1, Filename='EP01_01', OnsetFrame=1, ApexFrame=2, OffsetFrame=3)
        row['Estimated Emotion'] = 'disgust'
        out = self.root / 'run'
        with self.assertRaises(ValueError):
            build([row], self.root, out, None, {}, launcher=True)
        self.assertFalse((out / 'manifest.jsonl').exists())
