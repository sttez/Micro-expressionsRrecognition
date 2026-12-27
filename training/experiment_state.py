"""Experiment checkpoints, train-only class weighting and training curves."""

import inspect
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    kwargs = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    return torch.load(path, map_location="cpu", **kwargs)


def random_state(loaders, device):
    name, keys, pos, gaussian, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, gaussian, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                loaders={key: loader.generator.get_state() for key, loader in loaders.items()})


def restore_random_state(state, loaders, device):
    random.setstate(state["python"])
    name, keys, pos, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    for key, loader in loaders.items():
        loader.generator.set_state(state["loaders"][key])


def training_loss(method, records, class_count, gamma, device):
    if method == "ce":
        return F.cross_entropy
    if method == "weighted-ce":
        counts = np.bincount([r["label"] for r in records], minlength=class_count)
        weights = np.zeros(class_count, dtype=np.float32)
        present = counts > 0
        weights[present] = len(records) / (present.sum() * counts[present])
        weights = torch.tensor(weights, device=device)
        return torch.nn.CrossEntropyLoss(weight=weights)

    def focal(logits, target):
        ce = F.cross_entropy(logits, target, reduction="none")
        return ((1 - (-ce).exp()).pow(gamma) * ce).mean()
    return focal


def plot_history(path, history):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 3.4), tight_layout=True)
    FigureCanvasAgg(fig)
    loss, scores = fig.subplots(1, 2)
    epochs = [row["epoch"] for row in history]
    for key, label in (("train_loss", "Train"), ("val_loss", "Validation")):
        loss.plot(epochs, [row[key] for row in history], label=label, marker=".")
    for key in ("uf1", "uar", "accuracy"):
        scores.plot(epochs, [row[key] for row in history], label=key.upper(), marker=".")
    scores.set_ylim(0, 1.03)
    for ax, label in ((loss, "Loss"), (scores, "Validation score")):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.legend()
    fig.savefig(path, dpi=120)


def verify_resume(path, config):
    saved = json.loads(path.read_text(encoding="utf-8"))
    current = json.loads(json.dumps(config, default=str))
    changed = [key for key in current if key not in ("output", "resume", "manifest")
               and current[key] != saved.get(key)]
    if changed:
        raise ValueError("Resume configuration differs: " + ", ".join(changed))
