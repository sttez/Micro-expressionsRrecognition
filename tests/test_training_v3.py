"""Synthetic event fixtures for grouping, metric conventions and checkpoint selection."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from preprocessing.dataset import LABELS
from training import train_v3
from training.event_evaluation import event_metrics, subject_folds


class TrainingProtocolTests(unittest.TestCase):
    def test_subject_disjoint_and_event_coverage(self):
        records = [dict(subject=s, event_id=f"{s}-{i}") for s in range(7) for i in range(s + 1)]
        for protocol in ("loso", "group-kfold"):
            groups = subject_folds(records, protocol, folds=3)
            self.assertEqual(groups, subject_folds(records, protocol, folds=3))
            tested = []
            for fold in groups:
                train, val, test = (set(fold[key]) for key in ("train", "val", "test"))
                self.assertTrue(train and val and test)
                self.assertFalse(train & val or train & test or val & test)
                self.assertEqual(train | val | test, {str(i) for i in range(7)})
                tested.extend(test)
            self.assertEqual(sorted(tested), list("0123456"))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            subject_folds(records + records[:1])

    def test_fixed_class_metrics(self):
        scores, matrix = event_metrics([0, 0, 1], [0, 1, 1], 3)
        self.assertEqual(matrix.tolist(), [[1, 1, 0], [0, 1, 0], [0, 0, 0]])
        self.assertAlmostEqual(scores["uf1"], 4 / 9)
        self.assertAlmostEqual(scores["uar"], 0.5)
        self.assertAlmostEqual(scores["accuracy"], 2 / 3)

    def test_restores_backend_flags_on_failure(self):
        before = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark,
                  torch.backends.cudnn.deterministic)
        def fail(_args):
            torch.use_deterministic_algorithms(not before[0])
            torch.backends.cudnn.benchmark = not before[1]
            torch.backends.cudnn.deterministic = not before[2]
            raise RuntimeError("test failure")
        with patch.object(train_v3, "run_experiment", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                train_v3.main(["--manifest", "unused", "--output", "unused"])
        after = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark,
                 torch.backends.cudnn.deterministic)
        self.assertEqual(before, after)

    def test_cli_reloads_best_and_augments_only_training(self):
        original_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, original_threads)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            config = dict(version="aligned-v1", image_size=16, sequence_length=3, sampling="uniform")
            manifest = base / "manifest.jsonl"
            records = []
            for i in range(3):
                path = base / f"event{i}.npz"
                np.savez(path, images=np.full((3, 16, 16), i / 3, np.float32),
                         landmarks=np.full((3, 68, 2), i / 3, np.float32),
                         flows=np.zeros((2, 2, 16, 16), np.float32))
                records.append(dict(subject=str(i), event_id=str(i), label=i, path=path.name,
                                    class_names=LABELS, preprocessing_config=config))
            manifest.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
            output = base / "out"
            actual_pass = train_v3.epoch_pass
            eval_states = []

            def observe(model, loader, device, amp, optimizer=None, scaler=None, *extra):
                self.assertEqual(loader.dataset.augment, optimizer is not None)
                result = actual_pass(model, loader, device, amp, optimizer, scaler, *extra)
                if optimizer is None:
                    eval_states.append(model.classifier[-1].weight.detach().clone())
                    # Keep validation scores tied so epoch one wins and patience fires.
                    return result[0], result[1], list(result[1])
                return result

            args = ["--manifest", str(manifest), "--output", str(output), "--device", "cpu",
                    "--epochs", "4", "--patience", "1", "--experiment", "landmark-only",
                    "--loss", "weighted-ce"]
            def interrupt_epoch(*values):
                if len(eval_states) == 1:
                    raise InterruptedError("simulated stop after first epoch")
                return observe(*values)
            with patch.object(train_v3, "epoch_pass", side_effect=interrupt_epoch):
                with self.assertRaises(InterruptedError):
                    train_v3.main(args)
            self.assertTrue((output / "fold_01" / "last.pth").is_file())
            with patch.object(train_v3, "epoch_pass", side_effect=observe):
                scores = train_v3.main(args + ["--resume"])
            with patch.object(train_v3, "epoch_pass", side_effect=AssertionError("already completed")):
                self.assertEqual(train_v3.main(args + ["--resume"]), scores)
            self.assertEqual(scores["events"], 3)
            with (output / "predictions.csv").open() as file:
                self.assertEqual({row["event_id"] for row in csv.DictReader(file)}, {"0", "1", "2"})
            self.assertEqual(len(eval_states), 9)
            for i in range(3):
                first, second, restored = eval_states[i * 3:i * 3 + 3]
                self.assertFalse(torch.equal(first, second))
                self.assertTrue(torch.equal(first, restored))
                state = train_v3.load_checkpoint(output / f"fold_{i + 1:02d}" / "best_model.pth")
                self.assertEqual(state["epoch"], 1)
                self.assertEqual(state["preprocessing_config"], config)
                self.assertEqual(state["sequence_length"], 3)
                self.assertEqual(state["image_size"], 16)
                self.assertEqual(state["class_names"], LABELS)


if __name__ == "__main__":
    unittest.main()
