from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


LABELS = [f"label_{i}" for i in range(18)]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate precomputed LLM scores on train/val.")
    parser.add_argument("--model", required=True, help="Model name in results/{set}/{model}.csv")
    parser.add_argument("--set", dest="split", choices=("train", "val"), required=True)
    return parser.parse_args()


def read_csv(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    args = parse_args()
    root = Path(__file__).resolve().parent
    truth_path = root.parent / "data" / "raw" / f"{args.split}.csv"
    pred_path = root / "results" / args.split / f"{args.model}.csv"

    truth_rows = read_csv(truth_path)
    pred_rows = read_csv(pred_path)
    pred_by_id = {row["example_id"]: row for row in pred_rows}

    print(f"set={args.split} model={args.model} threshold=0.5")
    print("label       valid  miss     tp     fp     fn  precision   recall       f1")

    macro = []
    micro_tp = micro_fp = micro_fn = 0
    for label in LABELS:
        tp = fp = fn = missing = valid = 0
        for truth in truth_rows:
            example_id = truth["example_id"]
            pred = pred_by_id.get(example_id)
            if pred is None:
                missing += 1
                continue
            try:
                score = float(pred[label])
            except (KeyError, ValueError):
                missing += 1
                continue
            if math.isnan(score):
                missing += 1
                continue

            valid += 1
            actual = truth[label] == "1"
            guessed = score >= 0.5
            tp += int(actual and guessed)
            fp += int((not actual) and guessed)
            fn += int(actual and (not guessed))

        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = 2 * tp / (2 * tp + fp + fn)
        macro.append(f1)
        micro_tp += tp
        micro_fp += fp
        micro_fn += fn
        print(
            f"{label:<8} {valid:>6} {missing:>5} {tp:>6} {fp:>6} {fn:>6} "
            f"{precision:>10.4f} {recall:>8.4f} {f1:>8.4f}"
        )

    micro_f1 = 2 * micro_tp / (2 * micro_tp + micro_fp + micro_fn)
    print()
    print(f"f1_macro={sum(macro) / len(macro):.6f}")
    print(f"f1_micro={micro_f1:.6f}")


if __name__ == "__main__":
    main()
