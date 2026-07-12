from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from classifier import DEFAULT_CONFIG, MultimodalClassifier, N_LABELS
from data.load import LABEL_INDEX, load_file, load_folds


ROOT = Path(__file__).resolve().parent


DEFAULT_TRAIN = {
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
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", type=Path, required=True)
    return parser.parse_args()


def read_config(config_dir: Path):
    config = yaml.safe_load((config_dir / "config.yaml").read_text(encoding="utf-8"))
    train = {**DEFAULT_TRAIN, **config["train"]}
    train["dataset_dir"] = Path(train["dataset_dir"])
    return train, config.get("classifier", DEFAULT_CONFIG)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device(name: str):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def to_device(batch, dev):
    return [x.to(dev) for x in batch]


def class_pos_weight(labels: torch.Tensor):
    pos = labels.sum(dim=0)
    neg = labels.shape[0] - pos
    return neg / pos.clamp_min(1.0)


def route_logits(outputs, has_image, has_text):
    image_logits, text_logits, fused_logits = outputs
    routed = fused_logits.clone()
    image_only = (has_image > 0.5) & (has_text <= 0.5)
    text_only = (has_image <= 0.5) & (has_text > 0.5)
    routed[image_only] = image_logits[image_only]
    routed[text_only] = text_logits[text_only]
    return routed


def routed_loss(outputs, labels, has_image, has_text, criterion, drop_weight):
    image_logits, text_logits, fused_logits = outputs
    image_mask = has_image > 0.5
    text_mask = has_text > 0.5
    fused_mask = image_mask & text_mask
    loss = 0.0
    if image_mask.any():
        loss = loss + drop_weight / 2 * criterion(image_logits[image_mask], labels[image_mask]).mean()
    if text_mask.any():
        loss = loss + drop_weight / 2 * criterion(text_logits[text_mask], labels[text_mask]).mean()
    if fused_mask.any():
        loss = loss + (1 - drop_weight) * criterion(fused_logits[fused_mask], labels[fused_mask]).mean()
    return loss


def f1_score(logits, labels, average: str):
    pred = (torch.sigmoid(logits) >= 0.5).float()
    tp = (pred * labels).sum(dim=0)
    fp = (pred * (1 - labels)).sum(dim=0)
    fn = ((1 - pred) * labels).sum(dim=0)
    f1 = 2 * tp / (2 * tp + fp + fn).clamp_min(1e-8)
    if average == "macro":
        return f1.mean().item()
    return (2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum()).clamp_min(1e-8)).item()


def weighted_f1(outputs, labels, has_image, has_text, drop_weight, average: str):
    terms = [
        (outputs[0], has_image > 0.5, drop_weight / 2),
        (outputs[1], has_text > 0.5, drop_weight / 2),
        (outputs[2], (has_image > 0.5) & (has_text > 0.5), 1 - drop_weight),
    ]
    tp = torch.zeros(labels.shape[1])
    fp = torch.zeros(labels.shape[1])
    fn = torch.zeros(labels.shape[1])
    for logits, mask, weight in terms:
        if weight == 0 or not mask.any():
            continue
        pred = (torch.sigmoid(logits[mask]) >= 0.5).float().cpu()
        y = labels[mask].cpu()
        tp += weight * (pred * y).sum(dim=0)
        fp += weight * (pred * (1 - y)).sum(dim=0)
        fn += weight * ((1 - pred) * y).sum(dim=0)
    f1 = 2 * tp / (2 * tp + fp + fn).clamp_min(1e-8)
    if average == "macro":
        return f1.mean().item()
    return (2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum()).clamp_min(1e-8)).item()


def unpack(batch, dev):
    return to_device(batch, dev)


def train_epoch(model, loader, criterion, optimizer, dev, drop_loss_weight):
    model.train()
    total = rows = 0
    for batch in loader:
        image, bert, clip, image_vae, vae_bert, vae_clip, llm, labels, has_image, has_text, _, _ = unpack(batch, dev)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(image, bert, clip, image_vae, vae_bert, vae_clip, llm)
        loss = routed_loss(outputs, labels, has_image, has_text, criterion, drop_loss_weight)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(labels)
        rows += len(labels)
    return total / rows


@torch.no_grad()
def evaluate(model, loader, criterion, dev, drop_loss_weight, drop_weight):
    model.eval()
    total = rows = 0
    labels_all, outputs_all, has_image_all, has_text_all = [], [], [], []
    for batch in loader:
        image, bert, clip, image_vae, vae_bert, vae_clip, llm, labels, has_image, has_text, _, _ = unpack(batch, dev)
        outputs = model(image, bert, clip, image_vae, vae_bert, vae_clip, llm)
        loss = routed_loss(outputs, labels, has_image, has_text, criterion, drop_loss_weight)
        total += loss.item() * len(labels)
        rows += len(labels)
        labels_all.append(labels.cpu())
        outputs_all.append(tuple(x.cpu() for x in outputs))
        has_image_all.append(has_image.cpu())
        has_text_all.append(has_text.cpu())

    labels = torch.cat(labels_all)
    outputs = tuple(torch.cat([item[i] for item in outputs_all]) for i in range(3))
    has_image = torch.cat(has_image_all)
    has_text = torch.cat(has_text_all)
    routed = route_logits(outputs, has_image, has_text)
    f1 = {}
    for name, logits in [("image", outputs[0]), ("text", outputs[1]), ("fused", outputs[2]), ("routed", routed)]:
        f1[f"{name}_macro"] = f1_score(logits, labels, "macro")
        f1[f"{name}_micro"] = f1_score(logits, labels, "micro")
    f1["weighted_macro"] = weighted_f1(outputs, labels, has_image, has_text, drop_weight, "macro")
    f1["weighted_micro"] = weighted_f1(outputs, labels, has_image, has_text, drop_weight, "micro")
    for name in ["image", "text", "fused", "routed", "weighted"]:
        f1[name] = f1[f"{name}_macro"]
    return total / rows, f1


@torch.no_grad()
def predict_test(model, loader, dev, out_path: Path):
    model.eval()
    rows = []
    for batch in loader:
        example_id, image, bert, clip, image_vae, vae_bert, vae_clip, llm, _, has_image, has_text, _, _ = unpack(batch, dev)
        outputs = model(image, bert, clip, image_vae, vae_bert, vae_clip, llm)
        probs = torch.sigmoid(route_logits(outputs, has_image, has_text)).cpu().numpy()
        for idx, prob in zip(example_id.cpu().numpy(), probs):
            rows.append([f"ex_{int(idx):05d}", *[f"{x:.6f}" for x in prob]])
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["example_id", *[f"label_{i}" for i in range(N_LABELS)]])
        writer.writerows(rows)


def write_metrics(writer, epoch, train_loss, val_loss, f1, best):
    writer.writerow([
        epoch,
        f"{train_loss:.8f}",
        f"{val_loss:.8f}",
        f"{f1['weighted_macro']:.8f}",
        f"{f1['weighted_micro']:.8f}",
        f"{f1['routed_macro']:.8f}",
        f"{f1['routed_micro']:.8f}",
        f"{f1['image_macro']:.8f}",
        f"{f1['image_micro']:.8f}",
        f"{f1['text_macro']:.8f}",
        f"{f1['text_micro']:.8f}",
        f"{f1['fused_macro']:.8f}",
        f"{f1['fused_micro']:.8f}",
        f"{best:.8f}",
    ])


def main():
    args = parse_args()
    config_dir = args.config_dir
    train, classifier_config = read_config(config_dir)
    seed_everything(train["seed"])
    dev = device(train["device"])
    val_fold = train["val_fold"]
    train_folds = [fold for fold in range(5) if fold != val_fold]

    train_loader = load_folds(train["dataset_dir"], train_folds, train["batch_size"], shuffle=True)
    val_loader = load_folds(train["dataset_dir"], [val_fold], train["batch_size"], shuffle=False)
    test_loader = load_file(train["dataset_dir"] / "test.parquet", train["batch_size"], include_id=True)

    model = MultimodalClassifier(classifier_config).to(dev)
    pos_weight = None if train["no_pos_weight"] else class_pos_weight(train_loader.dataset.tensors[LABEL_INDEX].to(dev))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=train["lr"], weight_decay=train["weight_decay"])

    best = -1.0
    best_epoch = 0
    metrics_path = config_dir / "metrics.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "train_loss",
            "val_loss",
            "weighted_macro",
            "weighted_micro",
            "routed_macro",
            "routed_micro",
            "image_macro",
            "image_micro",
            "text_macro",
            "text_micro",
            "fused_macro",
            "fused_micro",
            "best_weighted_macro",
        ])
        for epoch in range(1, train["max_epoch"] + 1):
            train_loss = train_epoch(model, train_loader, criterion, optimizer, dev, train["drop_loss_weight"])
            val_loss, f1 = evaluate(model, val_loader, criterion, dev, train["drop_loss_weight"], train["drop_weight"])
            if f1["weighted_macro"] > best:
                best = f1["weighted_macro"]
                best_epoch = epoch
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "epoch": epoch,
                        "val_f1": f1,
                        "classifier_config": classifier_config,
                        "train_config": train,
                    },
                    config_dir / "best.pt",
                )
            write_metrics(writer, epoch, train_loss, val_loss, f1, best)
            f.flush()
            print(
                f"epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
                f"weighted_macro={f1['weighted_macro']:.6f} image_macro={f1['image_macro']:.6f} "
                f"text_macro={f1['text_macro']:.6f} fused_macro={f1['fused_macro']:.6f}"
            )
            if epoch - best_epoch >= train["patience"]:
                break

    checkpoint = torch.load(config_dir / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    predict_test(model, test_loader, dev, config_dir / "submission.csv")


if __name__ == "__main__":
    main()
