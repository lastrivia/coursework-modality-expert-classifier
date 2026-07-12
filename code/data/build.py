from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]


N_LABELS = 18
DIM = 768
TEXT_DIM = 1536
LLM_MODELS = ("mimo-v2.5", "deepseek-v4-flash", "deepseek-v4-pro")
LABELS = [f"label_{i}" for i in range(N_LABELS)]
ABLATION_CHOICES = {"image", "clip", "bert", "llm"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--llm-dir", type=Path, default=ROOT / "llm" / "results")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--vae-dir", type=Path)
    parser.add_argument("--ablation", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    args.ablation = parse_ablation(args.ablation)
    return args


def parse_ablation(value: str):
    if not value:
        return set()
    parts = set(value.split("+"))
    unknown = parts - ABLATION_CHOICES
    if unknown:
        raise ValueError(f"unknown ablation: {sorted(unknown)}")
    return parts


def features(path: Path):
    return np.load(path)["features"].astype(np.float32)


def read_split(raw_dir: Path, split: str):
    df = pd.read_csv(raw_dir / f"{split}.csv")
    n = len(df)
    has_image = df["has_image"].astype(bool).to_numpy() if split == "test" else np.ones(n, dtype=bool)
    has_text = df["has_text"].astype(bool).to_numpy() if split == "test" else np.ones(n, dtype=bool)
    labels = df[LABELS].to_numpy(np.float32) if set(LABELS).issubset(df.columns) else None
    return {
        "df": df,
        "image": features(raw_dir / f"{split}_image.npz"),
        "text_bert": features(raw_dir / f"{split}_text_BERT.npz"),
        "text_clip": features(raw_dir / f"{split}_text_CLIP.npz"),
        "labels": labels,
        "has_image": has_image,
        "has_text": has_text,
    }


def ex_ids(df: pd.DataFrame):
    return df["example_id"].str.extract(r"(\d+)$", expand=False).astype(np.int32).to_numpy()


def llm_scores(split: str, ids: pd.Series, has_text: np.ndarray, llm_dir: Path):
    scores = np.zeros((len(ids), N_LABELS * len(LLM_MODELS)), dtype=np.float32)
    if split == "unlabeled":
        return scores, np.zeros(len(ids), dtype=bool)

    frames = {
        model: pd.read_csv(llm_dir / split / f"{model}.csv").set_index("example_id")
        for model in LLM_MODELS
    }
    present = ids.isin(frames[LLM_MODELS[0]].index).to_numpy()
    pro = frames["deepseek-v4-pro"].reindex(ids)[LABELS].to_numpy(np.float32)

    for i, model in enumerate(LLM_MODELS):
        values = frames[model].reindex(ids)[LABELS].to_numpy(np.float32)
        if model == "mimo-v2.5":
            values[np.isnan(values)] = pro[np.isnan(values)]
        scores[present, i * N_LABELS : (i + 1) * N_LABELS] = values[present]

    return scores, present & has_text


def combine(train, val):
    return {
        "df": pd.concat([train["df"], val["df"]], ignore_index=True),
        "image": np.concatenate([train["image"], val["image"]]),
        "text_bert": np.concatenate([train["text_bert"], val["text_bert"]]),
        "text_clip": np.concatenate([train["text_clip"], val["text_clip"]]),
        "labels": np.concatenate([train["labels"], val["labels"]]),
        "has_image": np.concatenate([train["has_image"], val["has_image"]]),
        "has_text": np.concatenate([train["has_text"], val["has_text"]]),
    }


def multilabel_folds(labels: np.ndarray, n_folds: int, seed: int):
    rng = np.random.default_rng(seed)
    y = (labels > 0).astype(np.int8)
    n = len(y)
    capacity = np.full(n_folds, n // n_folds)
    fold = np.full(n, -1)
    need_y = np.repeat((y.sum(axis=0) / n_folds)[None, :], n_folds, axis=0)
    need_n = capacity.astype(np.float64)
    todo = np.ones(n, dtype=bool)

    while True:
        counts = y[todo].sum(axis=0)
        labels_left = np.flatnonzero(counts > 0)
        if len(labels_left) == 0:
            break
        label = labels_left[np.argmin(counts[labels_left])]
        rows = np.flatnonzero(todo & (y[:, label] == 1))
        rng.shuffle(rows)
        for row in rows:
            if not todo[row]:
                continue
            cand = np.flatnonzero(need_n > 0)
            cand = cand[np.isclose(need_y[cand, label], need_y[cand, label].max())]
            cand = cand[np.isclose(need_n[cand], need_n[cand].max())]
            f = int(rng.choice(cand))
            fold[row] = f
            todo[row] = False
            need_n[f] -= 1
            need_y[f] -= y[row]

    rest = np.flatnonzero(todo)
    rng.shuffle(rest)
    for row in rest:
        cand = np.flatnonzero(need_n == need_n[need_n > 0].max())
        f = int(rng.choice(cand))
        fold[row] = f
        need_n[f] -= 1
    return fold.astype(np.int64)


def random_folds(n: int, n_folds: int, seed: int):
    rng = np.random.default_rng(seed)
    fold = np.empty(n, dtype=np.int64)
    for i, rows in enumerate(np.array_split(rng.permutation(n), n_folds)):
        fold[rows] = i
    return fold


def load_recon(path: Path, ids: np.ndarray, dim: int):
    data = np.load(path)
    order = pd.Series(np.arange(len(data["example_id"])), index=data["example_id"]).reindex(ids).to_numpy()
    return data["features"].astype(np.float32)[order.astype(np.int64), :dim]


def fold_vae(raw, folds: np.ndarray, vae_dir: Path | None, prefix: str):
    n = len(raw["df"])
    vae_image = np.zeros((n, DIM), dtype=np.float32)
    vae_text = np.zeros((n, TEXT_DIM), dtype=np.float32)
    has_vae = np.zeros(n, dtype=bool)
    if vae_dir is None:
        return vae_image, vae_text, has_vae

    ids = ex_ids(raw["df"])
    for f in range(folds.max() + 1):
        rows = np.flatnonzero(folds == f)
        vae_text[rows] = load_recon(vae_dir / "image_to_text" / f"{prefix}_{f}.npz", ids[rows], TEXT_DIM)
        vae_image[rows] = load_recon(vae_dir / "text_to_image" / f"{prefix}_{f}.npz", ids[rows], DIM)
        has_vae[rows] = True
    return vae_image, vae_text, has_vae


def test_vae(raw, vae_dir: Path | None):
    n = len(raw["df"])
    vae_image = np.zeros((n, DIM), dtype=np.float32)
    vae_text = np.zeros((n, TEXT_DIM), dtype=np.float32)
    has_vae = np.zeros(n, dtype=bool)
    if vae_dir is None:
        return vae_image, vae_text, has_vae

    ids = ex_ids(raw["df"])
    image_mask = raw["has_image"]
    text_mask = raw["has_text"]
    vae_text[image_mask] = load_recon(vae_dir / "image_to_text" / "test.npz", ids[image_mask], TEXT_DIM)
    vae_image[text_mask] = load_recon(vae_dir / "text_to_image" / "test.npz", ids[text_mask], DIM)
    has_vae[image_mask | text_mask] = True
    return vae_image, vae_text, has_vae


def fixed(values: np.ndarray, width: int):
    return pa.FixedSizeListArray.from_arrays(pa.array(values.astype(np.float32).reshape(-1), type=pa.float32()), width)


def apply_ablation(image, bert, clip, vae_image, vae_text, llm, ablation: set[str]):
    if "image" in ablation:
        image = np.zeros_like(image)
    if "bert" in ablation:
        bert = np.zeros_like(bert)
    if "clip" in ablation:
        clip = np.zeros_like(clip)
    if "llm" in ablation:
        llm = np.zeros_like(llm)
    return image, bert, clip, vae_image, vae_text, llm


def table(raw, rows, llm, has_llm, vae_image, vae_text, has_vae, ablation):
    labels = raw["labels"]
    y = np.zeros((len(rows), N_LABELS), dtype=np.float32) if labels is None else labels[rows]
    image, bert, clip, vi, vt, llm_values = apply_ablation(
        raw["image"][rows],
        raw["text_bert"][rows],
        raw["text_clip"][rows],
        vae_image[rows],
        vae_text[rows],
        llm[rows],
        ablation,
    )
    return pa.table(
        {
            "example_id": pa.array(ex_ids(raw["df"].iloc[rows]), type=pa.int32()),
            "has_image": pa.array(raw["has_image"][rows].astype(bool)),
            "has_text": pa.array(raw["has_text"][rows].astype(bool)),
            "has_llm": pa.array(has_llm[rows].astype(bool)),
            "has_vae": pa.array(has_vae[rows].astype(bool)),
            "is_labeled": pa.array(np.full(len(rows), labels is not None, dtype=bool)),
            "label": fixed(y, N_LABELS),
            "image": fixed(image, DIM),
            "text_bert": fixed(bert, DIM),
            "text_clip": fixed(clip, DIM),
            "vae_image": fixed(vi, DIM),
            "vae_text": fixed(vt, TEXT_DIM),
            "llm_score": fixed(llm_values, N_LABELS * len(LLM_MODELS)),
        }
    )


def write(path: Path, t: pa.Table):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, path, compression="zstd")


def write_folds(name: str, raw, folds, llm, has_llm, vae_image, vae_text, has_vae, out_dir: Path, ablation):
    for f in range(folds.max() + 1):
        rows = np.flatnonzero(folds == f)
        write(out_dir / f"{name}_{f}.parquet", table(raw, rows, llm, has_llm, vae_image, vae_text, has_vae, ablation))


def main():
    args = parse_args()
    train = read_split(args.raw_dir, "train")
    val = read_split(args.raw_dir, "val")
    unlabeled = read_split(args.raw_dir, "unlabeled")
    test = read_split(args.raw_dir, "test")

    train_llm, train_has_llm = llm_scores("train", train["df"]["example_id"], train["has_text"], args.llm_dir)
    val_llm, val_has_llm = llm_scores("val", val["df"]["example_id"], val["has_text"], args.llm_dir)
    unlabeled_llm, unlabeled_has_llm = llm_scores("unlabeled", unlabeled["df"]["example_id"], unlabeled["has_text"], args.llm_dir)
    test_llm, test_has_llm = llm_scores("test", test["df"]["example_id"], test["has_text"], args.llm_dir)

    labeled = combine(train, val)
    labeled_llm = np.concatenate([train_llm, val_llm])
    labeled_has_llm = np.concatenate([train_has_llm, val_has_llm])
    labeled_folds = multilabel_folds(labeled["labels"], args.folds, args.seed)
    unlabeled_folds = random_folds(len(unlabeled["df"]), args.folds, args.seed)

    labeled_vae_image, labeled_vae_text, labeled_has_vae = fold_vae(labeled, labeled_folds, args.vae_dir, "train")
    unlabeled_vae_image, unlabeled_vae_text, unlabeled_has_vae = fold_vae(unlabeled, unlabeled_folds, args.vae_dir, "unlabeled")
    test_vae_image, test_vae_text, test_has_vae = test_vae(test, args.vae_dir)

    write_folds("train", labeled, labeled_folds, labeled_llm, labeled_has_llm, labeled_vae_image, labeled_vae_text, labeled_has_vae, args.out_dir, args.ablation)
    write_folds("unlabeled", unlabeled, unlabeled_folds, unlabeled_llm, unlabeled_has_llm, unlabeled_vae_image, unlabeled_vae_text, unlabeled_has_vae, args.out_dir, args.ablation)
    write(args.out_dir / "test.parquet", table(test, np.arange(len(test["df"])), test_llm, test_has_llm, test_vae_image, test_vae_text, test_has_vae, args.ablation))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
