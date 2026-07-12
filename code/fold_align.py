from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, TensorDataset

from classifier import MultimodalClassifier
from data.load import LABEL_INDEX, LLM_INDEX, concat_datasets, load_file, read_parquet
from fold_train import class_pos_weight, device, evaluate as evaluate_heads, predict_test, seed_everything, to_device


ROOT = Path(__file__).resolve().parent
TARGETS = ("image", "text")


DEFAULT_ALIGN = {
    "dataset_dir": str(ROOT / "data" / "processed"),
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
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", type=Path, required=True)
    return parser.parse_args()


def read_config(config_dir: Path):
    config = yaml.safe_load((config_dir / "config.yaml").read_text(encoding="utf-8"))
    train = {**DEFAULT_ALIGN, **config["train"]}
    train["image"] = {**DEFAULT_ALIGN["image"], **train["image"]}
    train["text"] = {**DEFAULT_ALIGN["text"], **train["text"]}
    train["dataset_dir"] = Path(train["dataset_dir"])
    source = Path(config["from_pretrained"])
    if not source.is_absolute():
        source = config_dir / source
    if source.is_dir():
        source = source / "best.pt"
    return train, source.resolve()


class ProportionalBatchSampler:
    def __init__(self, n_labeled: int, n_unlabeled: int, batch_size: int):
        self.n_labeled = n_labeled
        self.n_unlabeled = n_unlabeled
        self.batch_size = batch_size

    def batch_sizes(self):
        labeled = [min(self.batch_size, self.n_labeled - start) for start in range(0, self.n_labeled, self.batch_size)]
        raw = [size * self.n_unlabeled / self.n_labeled for size in labeled]
        sizes = [math.floor(x) for x in raw]
        remain = self.n_unlabeled - sum(sizes)
        order = sorted(range(len(raw)), key=lambda i: raw[i] - sizes[i], reverse=True)
        for i in order[:remain]:
            sizes[i] += 1
        return sizes

    def __iter__(self):
        order = torch.randperm(self.n_unlabeled).tolist()
        start = 0
        for size in self.batch_sizes():
            yield order[start : start + size]
            start += size

    def __len__(self):
        return math.ceil(self.n_labeled / self.batch_size)


def load_train_dataset(dataset_dir: Path, folds: list[int]):
    return concat_datasets([read_parquet(dataset_dir / f"train_{fold}.parquet") for fold in folds])


def load_unlabeled_dataset(dataset_dir: Path):
    return concat_datasets([read_parquet(dataset_dir / f"unlabeled_{fold}.parquet") for fold in range(5)])


def replace_llm(dataset: TensorDataset, llm_score: torch.Tensor):
    tensors = list(dataset.tensors)
    tensors[LLM_INDEX] = llm_score.float()
    return TensorDataset(*tensors)


def params_for(model: MultimodalClassifier, target: str):
    modules = (model.image_bilinear, model.image_classifier) if target == "image" else (model.text_bilinear, model.text_classifier)
    return [p for module in modules for p in module.parameters()]


def freeze_for_align(model: MultimodalClassifier):
    for p in model.parameters():
        p.requires_grad = False
    for target in TARGETS:
        for p in params_for(model, target):
            p.requires_grad = True


def set_train_mode(model: MultimodalClassifier, active: dict[str, bool]):
    model.eval()
    if active["image"]:
        model.image_bilinear.train()
        model.image_classifier.train()
    if active["text"]:
        model.text_bilinear.train()
        model.text_classifier.train()


def forward_batch(model, batch, dev):
    image, bert, clip, image_vae, vae_bert, vae_clip, llm, labels, has_image, has_text, _, _ = to_device(batch, dev)
    outputs = model(image, bert, clip, image_vae, vae_bert, vae_clip, llm)
    both = (has_image > 0.5) & (has_text > 0.5)
    return outputs, both, labels, has_image, has_text


def target_index(target: str):
    return 0 if target == "image" else 1


def target_mask(target: str, has_image, has_text):
    return has_image > 0.5 if target == "image" else has_text > 0.5


def label_loss(target: str, outputs, labels, has_image, has_text, criterion):
    idx = target_index(target)
    mask = target_mask(target, has_image, has_text)
    return criterion(outputs[idx][mask], labels[mask]).mean()


def align_loss(target: str, outputs, both):
    idx = target_index(target)
    teacher = torch.sigmoid(outputs[2][both].detach())
    return F.binary_cross_entropy_with_logits(outputs[idx][both], teacher)


def side_state(model, target: str):
    prefixes = ("image_bilinear", "image_classifier") if target == "image" else ("text_bilinear", "text_classifier")
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith(prefixes)}


def load_side_state(model, state):
    model_state = model.state_dict()
    model_state.update(state)
    model.load_state_dict(model_state)


@torch.no_grad()
def pseudo_llm_scores(model, dataset: TensorDataset, batch_size: int, dev, iterations: int, eps: float):
    scores = torch.full_like(dataset.tensors[LLM_INDEX], 0.5)
    model.eval()
    for _ in range(iterations):
        loader = DataLoader(replace_llm(dataset, scores), batch_size=batch_size, shuffle=False)
        chunks = []
        for batch in loader:
            image, bert, clip, image_vae, vae_bert, vae_clip, llm, _, _, _, _, _ = to_device(batch, dev)
            prob = torch.sigmoid(model(image, bert, clip, image_vae, vae_bert, vae_clip, llm)[2]).clamp(eps, 1 - eps).cpu()
            chunks.append(torch.cat([prob, prob, prob], dim=1))
        scores = torch.cat(chunks)
    return scores


def train_epoch(model, labeled_loader, unlabeled_loader, criterion, optimizers, active, config, dev):
    set_train_mode(model, active)
    total = rows = 0
    losses_sum = {"image": 0.0, "text": 0.0}
    for labeled, unlabeled in zip(labeled_loader, unlabeled_loader):
        for optimizer in optimizers.values():
            optimizer.zero_grad(set_to_none=True)

        labeled_outputs, labeled_both, labels, has_image, has_text = forward_batch(model, labeled, dev)
        unlabeled_outputs, unlabeled_both, _, _, _ = forward_batch(model, unlabeled, dev)
        losses = {}
        for target in TARGETS:
            if not active[target]:
                continue
            cfg = config[target]
            losses[target] = (
                cfg["label_loss_weight"] * label_loss(target, labeled_outputs, labels, has_image, has_text, criterion)
                + cfg["labeled_align_loss_weight"] * align_loss(target, labeled_outputs, labeled_both)
                + cfg["unlabeled_align_loss_weight"] * align_loss(target, unlabeled_outputs, unlabeled_both)
            )
        loss = sum(losses.values())
        loss.backward()
        for target, optimizer in optimizers.items():
            if active[target]:
                optimizer.step()
        n = len(labels)
        rows += n
        total += loss.item() * n
        for target, value in losses.items():
            losses_sum[target] += value.item() * n
    return {"loss": total / rows, "image": losses_sum["image"] / rows, "text": losses_sum["text"] / rows}


def main():
    args = parse_args()
    config_dir = args.config_dir
    config, source = read_config(config_dir)
    seed_everything(config["seed"])
    dev = device(config["device"])

    checkpoint = torch.load(source, map_location=dev, weights_only=False)
    model = MultimodalClassifier(checkpoint["classifier_config"]).to(dev)
    model.load_state_dict(checkpoint["model_state"])

    val_fold = config["val_fold"]
    train_folds = [fold for fold in range(5) if fold != val_fold]
    labeled = load_train_dataset(config["dataset_dir"], train_folds)
    val = load_train_dataset(config["dataset_dir"], [val_fold])
    unlabeled_raw = load_unlabeled_dataset(config["dataset_dir"])

    pos_weight = None if config["no_pos_weight"] else class_pos_weight(labeled.tensors[LABEL_INDEX].to(dev))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    freeze_for_align(model)

    pseudo_scores = pseudo_llm_scores(model, unlabeled_raw, config["labeled_batch_size"], dev, config["pseudo_llm_score_iterations"], config["pseudo_llm_score_eps"])
    unlabeled = replace_llm(unlabeled_raw, pseudo_scores)

    labeled_loader = DataLoader(labeled, batch_size=config["labeled_batch_size"], shuffle=True)
    unlabeled_loader = DataLoader(unlabeled, batch_sampler=ProportionalBatchSampler(len(labeled), len(unlabeled), config["labeled_batch_size"]))
    val_loader = DataLoader(val, batch_size=config["labeled_batch_size"], shuffle=False)
    test_loader = load_file(config["dataset_dir"] / "test.parquet", config["labeled_batch_size"], include_id=True)
    optimizers = {
        target: torch.optim.AdamW(params_for(model, target), lr=config[target]["lr"], weight_decay=config["weight_decay"])
        for target in TARGETS
    }

    best = {target: -1.0 for target in TARGETS}
    best_epoch = {target: 0 for target in TARGETS}
    best_state = {target: side_state(model, target) for target in TARGETS}
    active = {target: True for target in TARGETS}
    metrics_path = config_dir / "metrics.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "train_loss",
            "train_image_loss",
            "train_text_loss",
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
            "best_image_macro",
            "best_text_macro",
        ])
        for epoch in range(1, config["max_epoch"] + 1):
            train_loss = train_epoch(model, labeled_loader, unlabeled_loader, criterion, optimizers, active, config, dev)
            _, f1 = evaluate_heads(model, val_loader, criterion, dev, 0.8, config["drop_weight"])
            for target in TARGETS:
                if f1[f"{target}_macro"] > best[target]:
                    best[target] = f1[f"{target}_macro"]
                    best_epoch[target] = epoch
                    best_state[target] = side_state(model, target)
                if active[target] and epoch - best_epoch[target] >= config[target]["patience"]:
                    active[target] = False
            writer.writerow([
                epoch,
                f"{train_loss['loss']:.8f}",
                f"{train_loss['image']:.8f}",
                f"{train_loss['text']:.8f}",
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
                f"{best['image']:.8f}",
                f"{best['text']:.8f}",
            ])
            f.flush()
            print(
                f"epoch={epoch:03d} weighted_macro={f1['weighted_macro']:.6f} "
                f"image_macro={f1['image_macro']:.6f} text_macro={f1['text_macro']:.6f} "
                f"fused_macro={f1['fused_macro']:.6f}"
            )
            if not any(active.values()):
                break

    load_side_state(model, best_state["image"])
    load_side_state(model, best_state["text"])
    _, f1 = evaluate_heads(model, val_loader, criterion, dev, 0.8, config["drop_weight"])
    torch.save(
        {
            "model_state": model.state_dict(),
            "best_epoch": best_epoch,
            "val_f1": f1,
            "source_checkpoint": str(source),
            "classifier_config": checkpoint["classifier_config"],
            "align_config": config,
        },
        config_dir / "best.pt",
    )
    predict_test(model, test_loader, dev, config_dir / "submission.csv")
    with (config_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        fields = [
            "image_best_epoch",
            "text_best_epoch",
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
        writer.writerow(fields)
        values = [
            best_epoch["image"],
            best_epoch["text"],
            f1["image_macro"],
            f1["text_macro"],
            f1["fused_macro"],
            f1["routed_macro"],
            f1["weighted_macro"],
            f1["image_micro"],
            f1["text_micro"],
            f1["fused_micro"],
            f1["routed_micro"],
            f1["weighted_micro"],
        ]
        writer.writerow(values)


if __name__ == "__main__":
    main()
