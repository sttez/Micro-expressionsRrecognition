"""Subject-disjoint cross-validation and event-level metrics."""

import random
from collections import Counter

import numpy as np


def subject_folds(records, protocol="loso", folds=5, val_fraction=0.2, seed=42):
    """Return subject lists for each split. Each subject is tested exactly once."""
    keys = [(str(row["subject"]), str(row["event_id"])) for row in records]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate (subject, event_id) in manifest")
    counts = Counter(subject for subject, _ in keys)
    subjects = sorted(counts)
    if len(subjects) < 3 or not 0 < val_fraction < 1:
        raise ValueError("Need at least three subjects and 0 < val_fraction < 1")
    if protocol == "loso":
        test_groups = [[subject] for subject in subjects]
    elif protocol == "group-kfold":
        if not 2 <= folds <= len(subjects):
            raise ValueError("folds must be between 2 and the number of subjects")
        shuffled = list(subjects)
        random.Random(seed).shuffle(shuffled)
        test_groups = [[] for _ in range(folds)]
        sizes = [0] * folds
        for subject in sorted(shuffled, key=counts.get, reverse=True):
            group = min(range(folds), key=sizes.__getitem__)
            test_groups[group].append(subject)
            sizes[group] += counts[subject]
    else:
        raise ValueError("Unknown protocol: " + protocol)
    result = []
    for index, test in enumerate(test_groups):
        remaining = sorted(set(subjects).difference(test))
        if len(remaining) < 2:
            raise ValueError("Too few subjects for a separate validation set; increase folds")
        random.Random(seed + index).shuffle(remaining)
        n_val = max(1, min(len(remaining) - 1, round(len(remaining) * val_fraction)))
        result.append(dict(train=sorted(remaining[n_val:]), val=sorted(remaining[:n_val]),
                           test=sorted(test)))
    return result


def event_metrics(labels, predictions, num_classes):
    """Macro F1 and macro recall over the fixed class list; undefined ratios are zero."""
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if labels.ndim != 1 or labels.shape != predictions.shape or not labels.size:
        raise ValueError("Expected equally sized, nonempty 1-D event labels and predictions")
    if (labels.min() < 0 or predictions.min() < 0 or
            max(labels.max(), predictions.max()) >= num_classes):
        raise ValueError("Invalid class index")
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    correct = matrix.diagonal()
    support = matrix.sum(axis=1)
    f1 = 2 * correct / np.maximum(support + matrix.sum(axis=0), 1)
    recall = correct / np.maximum(support, 1)
    scores = dict(uf1=float(f1.mean()), uar=float(recall.mean()),
                  accuracy=float(correct.sum() / labels.size), events=int(labels.size))
    return scores, matrix
