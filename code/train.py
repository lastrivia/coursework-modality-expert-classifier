from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml

from classifier import DEFAULT_CONFIG, MultimodalClassifier, N_LABELS
from data.load import load_folds
from fold_train import route_logits


ROOT = Path(__file__).resolve().parent
FOLDS = range(5)
SUMMARY_METRICS = [
    "image_macro",
    "text_macro",
    "fused_macro",
    "routed_macro",
    "weighted_macro",
    "image_micro",
    "text_micro",
    "fused_micro",
    "routed_micro",
    "weighted_micro",
]

F1_KEYS = {
    "image_macro": "image_macro",
    "text_macro": "text_macro",
    "fused_macro": "fused_macro",
    "routed_macro": "routed_macro",
    "weighted_macro": "weighted_macro",
    "image_micro": "image_micro",
    "text_micro": "text_micro",
    "fused_micro": "fused_micro",
    "routed_micro": "routed_micro",
    "weighted_micro": "weighted_micro",
}


DEFAULT_CONFIG_FULL = {
    "classifier": DEFAULT_CONFIG,
    "train": {
        "dataset_dir": str(ROOT / "data" / "processed"),
        "batch_size": 512,
        "lr": 1e-4,
        "weight_decay": 1e-2,
        "drop_weight": 0.3,
        "drop_loss_weight": 0.8,
        "max_epoch": 300,
        "patience": 40,
        "seed": 42,
        "device": "auto",
        "no_pos_weight": False,
    },
    "align": {
        "max_epoch": 100,
        "labeled_batch_size": 512,
        "weight_decay": 1e-2,
        "drop_weight": 0.3,
        "seed": 42,
        "device": "auto",
        "no_pos_weight": False,
        "pseudo_llm_score_iterations": 3,
        "pseudo_llm_score_eps": 1e-4,
        "image": {
            "lr": 1e-4,
            "patience": 15,
            "label_loss_weight": 0.02,
            "labeled_align_loss_weight": 0.23,
            "unlabeled_align_loss_weight": 0.75,
        },
        "text": {
            "lr": 1e-4,
            "patience": 15,
            "label_loss_weight": 0.02,
            "labeled_align_loss_weight": 0.23,
            "unlabeled_align_loss_weight": 0.75,
        },
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--python", default=sys.executable)
    return parser.parse_args()


def load_root_config(path: Path | None):
    if path is None:
        return deepcopy(DEFAULT_CONFIG_FULL)
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_yaml(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def run(cmd: list[str], cwd: Path, log_path: Path):
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise RuntimeError(f"failed: {' '.join(cmd)}; see {log_path}")


def run_many(jobs: list[tuple[list[str], Path]], workers: int):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, cmd, ROOT, log) for cmd, log in jobs]
        for future in as_completed(futures):
            future.result()


def prepare_train_configs(out_dir: Path, config: dict):
    dirs = []
    for fold in FOLDS:
        fold_dir = out_dir / str(fold)
        fold_config = deepcopy(config)
        fold_config.pop("align", None)
        fold_config["train"]["val_fold"] = fold
        write_yaml(fold_dir / "config.yaml", fold_config)
        dirs.append(fold_dir)
    return dirs


def prepare_align_configs(out_dir: Path, config: dict):
    dirs = []
    for fold in FOLDS:
        align_dir = out_dir / f"{fold}-align"
        train_config = deepcopy(config["align"])
        train_config.pop("workers", None)
        align_config = {
            "from_pretrained": f"../{fold}",
            "train": train_config,
        }
        align_config["train"]["dataset_dir"] = config["train"]["dataset_dir"]
        align_config["train"]["val_fold"] = fold
        write_yaml(align_dir / "config.yaml", align_config)
        dirs.append(align_dir)
    return dirs


def summarize_train(out_dir: Path):
    rows = []
    for fold in FOLDS:
        ckpt = torch.load(out_dir / str(fold) / "best.pt", map_location="cpu", weights_only=False)
        f1 = ckpt["val_f1"]
        row = {"fold": fold, "best_epoch": ckpt["epoch"]}
        row.update({field: f1[key] for field, key in F1_KEYS.items()})
        rows.append(row)
    write_summary(out_dir / "summary.csv", out_dir / "summary.txt", rows, ["fold", "best_epoch"])


def summarize_align(out_dir: Path):
    rows = []
    for fold in FOLDS:
        with (out_dir / f"{fold}-align" / "summary.csv").open("r", encoding="utf-8", newline="") as f:
            row = next(csv.DictReader(f))
        rows.append(
            {
                "fold": fold,
                "image_best_epoch": int(row["image_best_epoch"]),
                "text_best_epoch": int(row["text_best_epoch"]),
                **{metric: float(row[metric]) for metric in SUMMARY_METRICS},
            }
        )
    write_summary(out_dir / "align_summary.csv", out_dir / "align_summary.txt", rows, ["fold", "image_best_epoch", "text_best_epoch"])


def write_summary(csv_path: Path, txt_path: Path, rows: list[dict], leading: list[str]):
    fields = [*leading, *SUMMARY_METRICS]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [",".join(fields)]
    for row in rows:
        values = [str(row[field]) if field in leading else f"{row[field]:.4f}" for field in fields]
        lines.append(",".join(values))
    lines.append("")
    for metric in SUMMARY_METRICS:
        lines.append(f"mean_{metric}={sum(row[metric] for row in rows) / len(rows):.4f}")
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(txt_path.read_text(encoding="utf-8"))


def read_submission(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], [row[0] for row in rows[1:]], np.array([[float(x) for x in row[1:]] for row in rows[1:]])


def write_submission(path: Path, header, ids, values, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for example_id, row in zip(ids, values):
            if binary:
                writer.writerow([example_id, *[str(int(x)) for x in row]])
            else:
                writer.writerow([example_id, *[f"{x:.6f}" for x in row]])


def ensemble(out_dir: Path):
    header = ids = None
    arrays = []
    for fold in FOLDS:
        current_header, current_ids, probs = read_submission(out_dir / f"{fold}-align" / "submission.csv")
        if header is None:
            header, ids = current_header, current_ids
        arrays.append(probs)
    stack = np.stack(arrays).clip(1e-6, 1 - 1e-6)
    probs = 1 / (1 + np.exp(-np.log(stack / (1 - stack)).mean(axis=0)))
    write_submission(out_dir / "ensemble" / "submission.csv", header, ids, probs)
    return header, ids, probs


@torch.no_grad()
def val_probs(checkpoint_path: Path, fold: int, dataset_dir: Path, batch_size: int, dev):
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    model = MultimodalClassifier(ckpt["classifier_config"]).to(dev)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    loader = load_folds(dataset_dir, [fold], batch_size, False)
    probs, labels = [], []
    for batch in loader:
        batch = [x.to(dev) for x in batch]
        image, bert, clip, image_vae, vae_bert, vae_clip, llm, label, has_image, has_text, _, _ = batch
        outputs = model(image, bert, clip, image_vae, vae_bert, vae_clip, llm)
        probs.append(torch.sigmoid(route_logits(outputs, has_image, has_text)).cpu())
        labels.append(label.cpu())
    return torch.cat(probs), torch.cat(labels)


def f1_by_threshold(probs, labels, thresholds):
    pred = probs.unsqueeze(0) >= thresholds.view(-1, 1, 1)
    y = labels.unsqueeze(0).bool()
    tp = (pred & y).sum(dim=1).float()
    fp = (pred & ~y).sum(dim=1).float()
    fn = (~pred & y).sum(dim=1).float()
    return 2 * tp / (2 * tp + fp + fn).clamp_min(1e-8)


def auto_threshold(out_dir: Path, header, ids, probs, config: dict):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    thresholds = torch.round(torch.arange(0.10, 0.901, 0.01), decimals=6)
    fold_f1 = []
    dataset_dir = Path(config["train"]["dataset_dir"])
    for fold in FOLDS:
        p, y = val_probs(out_dir / f"{fold}-align" / "best.pt", fold, dataset_dir, config["align"]["labeled_batch_size"], dev)
        fold_f1.append(f1_by_threshold(p, y, thresholds))
    fold_f1 = torch.stack(fold_f1)
    default_idx = int(torch.argmin(torch.abs(thresholds - 0.5)))
    default = fold_f1[:, default_idx, :]
    delta = fold_f1 - default[:, None, :]
    selected = torch.full((N_LABELS,), 0.5)
    rows = []
    for label in range(N_LABELS):
        agree = (delta[:, :, label] > 1e-8).sum(dim=0)
        mean_delta = delta[:, :, label].mean(dim=0)
        candidates = (agree >= 3) & (mean_delta > 0)
        idx = int(torch.argmax(torch.where(candidates, mean_delta, torch.full_like(mean_delta, -1e9))).item()) if candidates.any() else default_idx
        selected[label] = thresholds[idx]
        rows.append([label, float(thresholds[idx]), int(agree[idx]), float(mean_delta[idx]), float(default[:, label].mean()), float(fold_f1[:, idx, label].mean())])

    binary = torch.from_numpy(probs).float() >= selected.view(1, -1)
    write_submission(out_dir / "ensemble-auto" / "submission.csv", header, ids, binary.numpy(), binary=True)
    with (out_dir / "ensemble-auto" / "thresholds.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "threshold", "agree_folds", "mean_delta", "default_f1_mean", "selected_f1_mean"])
        writer.writerows(rows)


def main():
    args = parse_args()
    config = load_root_config(args.config)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_yaml(args.out_dir / "config.yaml", config)

    train_dirs = prepare_train_configs(args.out_dir, config)
    train_jobs = [([args.python, str(ROOT / "fold_train.py"), "--config-dir", str(path)], path / "train.log") for path in train_dirs]
    print("Pre-train started.")
    run_many(train_jobs, args.workers)
    summarize_train(args.out_dir)
    print("Pre-train finished.")

    align_dirs = prepare_align_configs(args.out_dir, config)
    align_workers = int(config["align"].get("workers") or args.workers)
    align_jobs = [([args.python, str(ROOT / "fold_align.py"), "--config-dir", str(path)], path / "align.log") for path in align_dirs]
    print("Align started.")
    run_many(align_jobs, align_workers)
    summarize_align(args.out_dir)
    print("Align finished.")

    header, ids, probs = ensemble(args.out_dir)
    auto_threshold(args.out_dir, header, ids, probs, config)
    print(f"Results in {args.out_dir}")


if __name__ == "__main__":
    main()
