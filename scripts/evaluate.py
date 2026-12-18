import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils import compute_eer


def load_predictions(path):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV found inside {path}")
            with zf.open(csv_names[0]) as f:
                df = pd.read_csv(f)
    else:
        df = pd.read_csv(path)

    if "audio_id" not in df.columns or "logit" not in df.columns:
        raise ValueError(
            f"Expected columns ['audio_id', 'logit'] in {path}, got {list(df.columns)}"
        )
    return df[["audio_id", "logit"]].copy()


def load_labels(path):
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)

    id_col = "audio_id" if "audio_id" in df.columns else "id"
    if id_col not in df.columns or "label" not in df.columns:
        raise ValueError(
            f"Expected id/audio_id and label columns in {path}, got {list(df.columns)}"
        )
    out = df[[id_col, "label"]].rename(columns={id_col: "audio_id"})
    return out


def summarize_scores(df, name):
    scores = df["logit"].to_numpy()
    print(f"\n[{name}] N={len(scores):,}")
    print(
        f"  mean={scores.mean():.4f} | std={scores.std():.4f} | "
        f"min={scores.min():.4f} | median={np.median(scores):.4f} | max={scores.max():.4f}"
    )


def compare_with_reference(pred_df, ref_df):
    merged = pred_df.merge(ref_df, on="audio_id", suffixes=("_new", "_ref"))
    print(
        f"\nComparison vs Official Submission: matched {len(merged):,} / "
        f"{len(ref_df):,} reference rows"
    )
    if len(merged) == 0:
        print("  ERROR: No overlapping audio_id values!")
        return

    new_s = merged["logit_new"].to_numpy()
    ref_s = merged["logit_ref"].to_numpy()
    p_r, _ = pearsonr(new_s, ref_s)
    s_r, _ = spearmanr(new_s, ref_s)
    mae = np.mean(np.abs(new_s - ref_s))
    max_diff = np.max(np.abs(new_s - ref_s))
    print(f"  Pearson r  : {p_r:.5f}")
    print(f"  Spearman r : {s_r:.5f}")
    print(f"  MAE        : {mae:.5f} (max abs diff: {max_diff:.5f})")


def evaluate_with_labels(pred_df, label_df, name):
    merged = pred_df.merge(label_df, on="audio_id")
    if len(merged) == 0:
        print(f"\n[{name}] ERROR: No overlapping audio_id values with labels!")
        return

    y_true = merged["label"].to_numpy()
    y_score = merged["logit"].to_numpy()
    eer, thresh = compute_eer(y_true, y_score)
    bonafide = y_score[y_true == 1]
    spoof = y_score[y_true == 0]

    print(f"\n[{name}] Ground-Truth Evaluation (N={len(merged):,})")
    print(f"  EER        : {eer * 100:.2f}% (threshold={thresh:.4f})")
    print(
        f"  Bonafide   : mean={bonafide.mean():.3f}, std={bonafide.std():.3f}, "
        f"min={bonafide.min():.3f}, max={bonafide.max():.3f}"
    )
    print(
        f"  Spoof      : mean={spoof.mean():.3f}, std={spoof.std():.3f}, "
        f"min={spoof.min():.3f}, max={spoof.max():.3f}"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate predictions against ground truth and/or official submission."
    )
    parser.add_argument(
        "--pred",
        type=str,
        required=True,
        help="Path to predicted CSV or submission ZIP.",
    )
    parser.add_argument(
        "--reference",
        type=str,
        default=None,
        help="Optional path to official submission CSV or ZIP for score correlation check.",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Optional path to ground-truth labels CSV or Parquet (columns: id/audio_id, label).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    pred_df = load_predictions(args.pred)
    summarize_scores(pred_df, f"Predictions ({Path(args.pred).name})")

    if args.reference is not None:
        ref_df = load_predictions(args.reference)
        summarize_scores(ref_df, f"Official Reference ({Path(args.reference).name})")
        compare_with_reference(pred_df, ref_df)

    if args.labels is not None:
        label_df = load_labels(args.labels)
        evaluate_with_labels(pred_df, label_df, Path(args.pred).name)
        if args.reference is not None:
            evaluate_with_labels(ref_df, label_df, Path(args.reference).name)


if __name__ == "__main__":
    main()
