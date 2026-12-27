"""Train V3, its ablations, or the V2 baseline with subject-disjoint evaluation."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path

# Configure cuBLAS before PyTorch can initialize CUDA in a standalone run.
if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader

from training.experiment_state import (
    git_revision, load_checkpoint, plot_history, random_state, restore_random_state,
    save_checkpoint, training_loss, verify_resume,
)
from training.event_evaluation import event_metrics, subject_folds


EXPERIMENTS = {
    "v2": {}, "v3": {},
    "plain": {"temporal_attention": False, "gated_fusion": False, "spatial_attention": False},
    "only-temporal": {"gated_fusion": False, "spatial_attention": False},
    "only-spatial": {"temporal_attention": False, "gated_fusion": False},
    "only-gate": {"temporal_attention": False, "spatial_attention": False},
    "no-temporal": {"temporal_attention": False},
    "no-gate": {"gated_fusion": False},
    "no-spatial": {"spatial_attention": False},
    "no-motion": {"motion": False},
    "roi": {"roi": True},
    "image-only": {"modalities": ("image",)},
    "landmark-only": {"modalities": ("landmark",)},
    "flow-only": {"modalities": ("flow",)},
    "no-image": {"modalities": ("landmark", "flow")},
    "no-landmark": {"modalities": ("image", "flow")},
    "no-flow": {"modalities": ("image", "landmark")},
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", choices=("loso", "group-kfold"), default="loso")
    parser.add_argument("--folds", type=int, default=5, help="Outer folds for group-kfold")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="v3")
    parser.add_argument("--resume", action="store_true", help="Continue the same experiment from its last complete epoch")
    parser.add_argument("--loss", choices=("ce", "weighted-ce", "focal"), default="ce")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sequence-length", type=int, help="Defaults to the manifest value")
    parser.add_argument("--image-size", type=int, help="Defaults to the manifest value")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision")
    parser.add_argument("--no-augment", action="store_true", help="Disable train-time augmentation")
    args = parser.parse_args(argv)
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.workers < 0:
        parser.error("epochs, patience, batch-size must be positive; workers must be nonnegative")
    if not args.lr > 0 or not args.weight_decay >= 0 or not 0 <= args.seed < 2**32:
        parser.error("Invalid learning rate, weight decay or seed")
    if not math.isfinite(args.focal_gamma) or args.focal_gamma < 0:
        parser.error("focal-gamma must be finite and nonnegative")
    return args


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def preprocessing_config(records, args):
    config = dict(records[0].get("preprocessing_config") or {})
    if config.get("version") != "aligned-v1" or config.get("sampling") not in ("uniform", "apex", "fixed"):
        raise ValueError("Unsupported preprocessing_config version or sampling")
    if not {"sequence_length", "image_size"} <= config.keys():
        raise ValueError("Missing preprocessing dimensions")
    if any((r.get("preprocessing_config") or {}) != config for r in records):
        raise ValueError("Inconsistent preprocessing_config across events")
    for field, default, minimum in (("sequence_length", 32, 2), ("image_size", 128, 16)):
        requested = getattr(args, field)
        stored = config.get(field)
        if stored is not None and requested is not None and int(stored) != requested:
            raise ValueError(f"{field} conflicts with manifest preprocessing_config")
        value = int(stored if stored is not None else requested if requested is not None else default)
        if value < minimum:
            raise ValueError(f"{field} must be at least {minimum}")
        config[field] = value
    return config


def save_json(path, values):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(values, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    temporary.replace(path)


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_model(experiment, kwargs):
    if experiment == "v2":
        from models.microexpression_model import MicroExpressionModel
        return MicroExpressionModel(**kwargs)
    from models.maf_bilstm import MAFBiLSTM
    return MAFBiLSTM(**kwargs)


def epoch_pass(model, loader, device, amp, optimizer=None, scaler=None, criterion=torch.nn.functional.cross_entropy):
    training = optimizer is not None
    model.train(training)
    loss_sum, labels, predictions = 0.0, [], []
    with torch.set_grad_enabled(training):
        for batch in loader:
            images, landmarks, flows, target = (tensor.to(device) for tensor in batch)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(images, landmarks, flows)
                loss = criterion(logits, target)
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            loss_sum += float(loss.detach()) * len(target)
            labels.extend(target.tolist())
            predictions.extend(logits.detach().argmax(1).tolist())
    if not math.isfinite(loss_sum):
        raise FloatingPointError("Nonfinite loss")
    return loss_sum / len(labels), labels, predictions


def run_fold(args, records, groups, number, directory, classes, config, device):
    from preprocessing.dataset import EventDataset
    seed = args.seed + number
    set_seed(seed)
    directory.mkdir(exist_ok=args.resume)
    completed = directory / "result.json"
    if args.resume and completed.is_file():
        result = json.loads(completed.read_text(encoding="utf-8"))
        return result["predictions"], result["metrics"]
    save_json(directory / "subjects.json", groups)
    loaders, subsets = {}, {}
    for role, members in groups.items():
        members = set(members)
        subset = [row for row in records if str(row["subject"]) in members]
        subsets[role] = subset
        train = role == "train"
        dataset = EventDataset(subset, augment=train and not args.no_augment,
                               sequence_length=config["sequence_length"], image_size=config["image_size"])
        if len(dataset) != len(subset):
            raise ValueError("Expected one dataset item per manifest event")
        loaders[role] = DataLoader(dataset, batch_size=args.batch_size, shuffle=train,
                                   num_workers=args.workers, worker_init_fn=seed_worker,
                                   generator=torch.Generator().manual_seed(seed))
    kwargs = dict(num_classes=len(classes), sequence_length=config["sequence_length"],
                  **EXPERIMENTS[args.experiment])
    model = build_model(args.experiment, kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    amp = device.type == "cuda" and not args.no_amp
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
    best_score, best_epoch, history = -1.0, 0, []
    checkpoint = directory / "best_model.pth"
    last = directory / "last.pth"
    start = 1
    if args.resume and last.is_file():
        state = load_checkpoint(last)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        restore_random_state(state["random_state"], loaders, device)
        history = state["history"]
        best_score, best_epoch = state["best_val_uf1"], state["best_epoch"]
        start = state["epoch"] + 1
        del state
    criterion = training_loss(args.loss, subsets["train"], len(classes), args.focal_gamma, device)
    metadata = dict(model_kwargs=kwargs, model_version="v2" if args.experiment == "v2" else "v3",
                    class_names=list(classes), sequence_length=config["sequence_length"],
                    image_size=config["image_size"], preprocessing_config=config)
    for epoch in range(start, args.epochs + 1):
        if epoch - 1 - best_epoch >= args.patience:
            break
        train_loss, _, _ = epoch_pass(model, loaders["train"], device, amp, optimizer, scaler, criterion)
        val_loss, labels, predictions = epoch_pass(model, loaders["val"], device, amp)
        scores, _ = event_metrics(labels, predictions, len(classes))
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, **scores))
        print(f"fold {number} epoch {epoch}: val UF1 {scores['uf1']:.4f}", flush=True)
        if scores["uf1"] > best_score:
            best_score, best_epoch = scores["uf1"], epoch
            save_checkpoint(checkpoint, dict(metadata, model_state_dict=model.state_dict(),
                                             epoch=epoch, best_val_uf1=best_score))
        save_checkpoint(last, dict(metadata, model_state_dict=model.state_dict(), epoch=epoch,
                                   optimizer_state_dict=optimizer.state_dict(), scaler_state_dict=scaler.state_dict(),
                                   random_state=random_state(loaders, device), history=history,
                                   best_epoch=best_epoch, best_val_uf1=best_score))
    save_csv(directory / "history.csv", history)
    plot_history(directory / "curves.png", history)
    model.load_state_dict(load_checkpoint(checkpoint)["model_state_dict"])
    _, labels, predictions = epoch_pass(model, loaders["test"], device, amp)
    if labels != [r["label"] for r in subsets["test"]]:
        raise ValueError("Test loader event ordering/labels differ from the manifest")
    rows = [dict(fold=number, subject=r["subject"], event_id=r["event_id"],
                 true_label=int(label), predicted_label=int(pred))
            for r, label, pred in zip(subsets["test"], labels, predictions)]
    metrics, _ = event_metrics(labels, predictions, len(classes))
    scores = dict(fold=number, best_epoch=best_epoch, best_val_uf1=best_score, **metrics)
    save_json(completed, dict(predictions=rows, metrics=scores))
    return rows, scores


def main(argv=None):
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = getattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: False)()
    cudnn_deterministic = torch.backends.cudnn.deterministic
    cudnn_benchmark = torch.backends.cudnn.benchmark
    try:
        return run_experiment(parse_args(argv))
    finally:
        if warn_only:
            torch.use_deterministic_algorithms(deterministic, warn_only=True)
        else:
            torch.use_deterministic_algorithms(deterministic)
        torch.backends.cudnn.deterministic = cudnn_deterministic
        torch.backends.cudnn.benchmark = cudnn_benchmark


def run_experiment(args):
    from preprocessing.dataset import LABELS, load_manifest
    records = load_manifest(args.manifest)
    if not records:
        raise ValueError("Empty manifest")
    if any(r["label"] not in range(len(LABELS)) for r in records):
        raise ValueError("Manifest has a label outside the class list")
    config = preprocessing_config(records, args)
    splits = subject_folds(records, args.protocol, args.folds, args.val_fraction, args.seed)
    if args.device != "cpu":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(output.iterdir()):
        raise ValueError("Choose an empty output directory for this experiment")
    experiment = dict(vars(args), preprocessing_config=config, model_kwargs=EXPERIMENTS[args.experiment],
                      class_names=list(LABELS), runtime_device=str(device), torch_version=str(torch.__version__),
                      manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                      selection_metric="validation UF1", macro_average="fixed classes; zero for undefined ratios")
    experiment["git_revision"] = git_revision()
    experiment["max_gradient_norm"] = 1.0
    config_path = output / "experiment.json"
    if args.resume:
        verify_resume(config_path, experiment)
    else:
        save_json(config_path, experiment)
    predictions, fold_scores = [], []
    for number, groups in enumerate(splits, 1):
        rows, scores = run_fold(args, records, groups, number, output / f"fold_{number:02d}",
                                LABELS, config, device)
        predictions.extend(rows)
        fold_scores.append(scores)
    keys = {(str(row["subject"]), str(row["event_id"])) for row in predictions}
    if len(keys) != len(records) or len(predictions) != len(records):
        raise RuntimeError("Outer folds must predict every event exactly once")
    totals, matrix = event_metrics([r["true_label"] for r in predictions],
                                  [r["predicted_label"] for r in predictions], len(LABELS))
    save_csv(output / "predictions.csv", predictions)
    save_csv(output / "fold_metrics.csv", fold_scores)
    save_csv(output / "confusion_matrix.csv",
             [dict(true_class=label, **dict(zip(LABELS, matrix[i]))) for i, label in enumerate(LABELS)])
    per_class = []
    for i, name in enumerate(LABELS):
        tp = int(matrix[i, i])
        support, selected = int(matrix[i].sum()), int(matrix[:, i].sum())
        per_class.append(dict(label=name, support=support, precision=tp/max(1,selected),
                              recall=tp/max(1,support), f1=2*tp/max(1,support+selected)))
    save_csv(output / "per_class.csv", per_class)
    save_json(output / "metrics.json", totals)
    print(json.dumps(totals))
    return totals


if __name__ == "__main__":
    main()
