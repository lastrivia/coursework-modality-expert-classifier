from __future__ import annotations

import argparse
import copy
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, TensorDataset

from vae import CrossModalVAE, vae_loss


ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIM = 768
TEXT_DIM = 1536
DIRECTIONS = {
    "image_to_text": (IMAGE_DIM, TEXT_DIM),
    "text_to_image": (TEXT_DIM, IMAGE_DIM),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "vae" / "results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--image-hidden-dim", type=int, default=1024)
    parser.add_argument("--text-hidden-dim", type=int, default=1536)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=1e-5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--test-ensemble", choices=("mean", "median"), default="median")
    return parser.parse_args()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def device(name: str):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def list_column(table, name: str, dim: int):
    values = np.asarray(table[name].combine_chunks().values, dtype=np.float32)
    return values.reshape(table.num_rows, dim)


def text_features(table):
    return np.concatenate([list_column(table, "text_bert", IMAGE_DIM), list_column(table, "text_clip", IMAGE_DIM)], axis=1)


def read_fold(path: Path, direction: str):
    table = pq.read_table(path, columns=["example_id", "has_image", "has_text", "image", "text_bert", "text_clip"])
    meta = table.select(["example_id", "has_image", "has_text"]).to_pandas()
    image = list_column(table, "image", IMAGE_DIM)
    text = text_features(table)
    keep = meta["has_image"].to_numpy(bool) & meta["has_text"].to_numpy(bool)
    ids = meta["example_id"].to_numpy(np.int32)[keep]
    if direction == "image_to_text":
        return ids, image[keep], text[keep]
    return ids, text[keep], image[keep]


def read_folds(dataset_dir: Path, folds: list[int], direction: str):
    ids, xs, ys = [], [], []
    for fold in folds:
        for prefix in ("train", "unlabeled"):
            fold_ids, x, y = read_fold(dataset_dir / f"{prefix}_{fold}.parquet", direction)
            ids.append(fold_ids)
            xs.append(x)
            ys.append(y)
    return np.concatenate(ids), np.concatenate(xs), np.concatenate(ys)


def read_test(path: Path, direction: str):
    table = pq.read_table(path, columns=["example_id", "has_image", "has_text", "image", "text_bert", "text_clip"])
    meta = table.select(["example_id", "has_image", "has_text"]).to_pandas()
    image = list_column(table, "image", IMAGE_DIM)
    text = text_features(table)
    if direction == "image_to_text":
        keep = meta["has_image"].to_numpy(bool)
        return meta["example_id"].to_numpy(np.int32)[keep], image[keep]
    keep = meta["has_text"].to_numpy(bool)
    return meta["example_id"].to_numpy(np.int32)[keep], text[keep]


def fold_plan(target_fold: int):
    return [(target_fold + i) % 5 for i in (1, 2, 3)], (target_fold + 4) % 5


def normalize(train_x, train_y, val_x, val_y):
    norm = {
        "x_mean": train_x.mean(axis=0, dtype=np.float64).astype(np.float32),
        "x_std": np.maximum(train_x.std(axis=0, dtype=np.float64).astype(np.float32), 1e-6),
        "y_mean": train_y.mean(axis=0, dtype=np.float64).astype(np.float32),
        "y_std": np.maximum(train_y.std(axis=0, dtype=np.float64).astype(np.float32), 1e-6),
    }
    train_x = ((train_x - norm["x_mean"]) / norm["x_std"]).astype(np.float32)
    train_y = ((train_y - norm["y_mean"]) / norm["y_std"]).astype(np.float32)
    val_x = ((val_x - norm["x_mean"]) / norm["x_std"]).astype(np.float32)
    val_y = ((val_y - norm["y_mean"]) / norm["y_std"]).astype(np.float32)
    return train_x, train_y, val_x, val_y, norm


def loader(x, y=None, batch_size=1024, shuffle=False, seed=42):
    tensors = (torch.from_numpy(x),) if y is None else (torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle, generator=torch.Generator().manual_seed(seed))


def run_epoch(model, data_loader, dev, beta, optimizer=None):
    model.train(optimizer is not None)
    total = np.zeros(3, dtype=np.float64)
    rows = 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in data_loader:
            x = x.to(dev)
            y = y.to(dev)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            y_hat, mu, logvar = model(x)
            loss, recon, kl = vae_loss(y_hat, y, mu, logvar, beta)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            n = len(x)
            total += np.array([loss.item(), recon.item(), kl.item()]) * n
            rows += n
    return tuple(total / rows)


def predict(model, x, norm, dev, batch_size):
    x = ((x - norm["x_mean"]) / norm["x_std"]).astype(np.float32)
    out = []
    model.eval()
    with torch.no_grad():
        for (batch,) in loader(x, batch_size=batch_size):
            y, _, _ = model(batch.to(dev))
            out.append(y.cpu().numpy())
    y = np.concatenate(out)
    return (y * norm["y_std"] + norm["y_mean"]).astype(np.float32)


def save_recon(args, direction, target_fold, model, norm, dev):
    for prefix in ("train", "unlabeled"):
        ids, x, _ = read_fold(args.dataset_dir / f"{prefix}_{target_fold}.parquet", direction)
        y = predict(model, x, norm, dev, args.batch_size)
        out = args.out_dir / direction / f"{prefix}_{target_fold}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, example_id=ids, features=y)


def ensemble(preds: list[np.ndarray], method: str):
    stack = np.stack(preds)
    if method == "mean":
        return stack.mean(axis=0, dtype=np.float32)
    unit = stack / (np.linalg.norm(stack, axis=2, keepdims=True) + 1e-8)
    dist = (1.0 - np.einsum("knd,lnd->nkl", unit, unit)).sum(axis=2)
    return stack[np.argmin(dist, axis=1), np.arange(stack.shape[1])].astype(np.float32)


def train_one(args, direction: str, target_fold: int, dev):
    train_folds, val_fold = fold_plan(target_fold)
    in_dim, out_dim = DIRECTIONS[direction]
    enc_hidden = args.image_hidden_dim if direction == "image_to_text" else args.text_hidden_dim
    dec_hidden = args.text_hidden_dim if direction == "image_to_text" else args.image_hidden_dim
    run_seed = args.seed + 97 * target_fold + (1000 if direction == "text_to_image" else 0)
    seed_everything(run_seed)

    print()
    print(f"{direction} fold={target_fold}")
    print(f"  train_folds={train_folds} val_fold={val_fold}")

    _, train_x, train_y = read_folds(args.dataset_dir, train_folds, direction)
    _, val_x, val_y = read_folds(args.dataset_dir, [val_fold], direction)
    train_x, train_y, val_x, val_y, norm = normalize(train_x, train_y, val_x, val_y)

    model = CrossModalVAE(in_dim, out_dim, enc_hidden, dec_hidden, args.latent_dim, args.dropout).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_loader = loader(train_x, train_y, args.batch_size, True, run_seed)
    val_loader = loader(val_x, val_y, args.batch_size, False, run_seed)

    best_epoch = 0
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best = {}
    wait = args.patience
    for epoch in range(1, args.epochs + 1):
        train_loss, train_recon, train_kl = run_epoch(model, train_loader, dev, args.beta, optimizer)
        val_loss, val_recon, val_kl = run_epoch(model, val_loader, dev, args.beta)
        if val_loss < best_val:
            best_epoch = epoch
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best = {
                "train_loss": train_loss,
                "train_recon": train_recon,
                "train_kl": train_kl,
                "val_loss": val_loss,
                "val_recon": val_recon,
                "val_kl": val_kl,
            }
            wait = args.patience
        else:
            wait -= 1
        print(
            f"  epoch={epoch:03d} train_loss={train_loss:.6f} train_recon={train_recon:.6f} train_kl={train_kl:.3f} "
            f"val_loss={val_loss:.6f} val_recon={val_recon:.6f} val_kl={val_kl:.3f} best_epoch={best_epoch}"
        )
        if wait <= 0:
            break

    model.load_state_dict(best_state)
    save_recon(args, direction, target_fold, model, norm, dev)
    test_ids, test_x = read_test(args.dataset_dir / "test.parquet", direction)
    test_pred = predict(model, test_x, norm, dev, args.batch_size)
    return {
        "direction": direction,
        "target_fold": target_fold,
        "train_folds": ",".join(map(str, train_folds)),
        "val_fold": val_fold,
        "best_epoch": best_epoch,
        **best,
    }, test_ids, test_pred


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = device(args.device)
    seed_everything(args.seed)
    print(f"device={dev}")

    rows = []
    for direction in DIRECTIONS:
        test_ids = None
        test_preds = []
        for fold in range(5):
            row, ids, pred = train_one(args, direction, fold, dev)
            rows.append(row)
            test_ids = ids
            test_preds.append(pred)
        out = args.out_dir / direction / "test.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, example_id=test_ids, features=ensemble(test_preds, args.test_ensemble))

    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.out_dir / "metrics.csv", index=False)
    print()
    print(metrics[["direction", "target_fold", "best_epoch", "train_loss", "train_recon", "val_loss", "val_recon"]].to_string(index=False))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
