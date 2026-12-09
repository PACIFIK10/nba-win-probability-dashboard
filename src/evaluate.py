"""
evaluate.py
-----------
Scores the trained model on the held-out TEST games (never used for
training or for choosing the epoch) and answers two questions:

1. Is it calibrated?  When the model says 70%, does the home team win about
   70% of the time?  (calibration curve, binned by predicted probability)
2. How does accuracy change as the game goes on?  (metrics by game stage)

Writes:
    models/eval_metrics.json        numbers, for the README and the dashboard
    docs/model_evaluation.png       two-panel chart for the README

Usage:
    python src/evaluate.py
"""
import json
import os

import numpy as np
import pandas as pd
import torch

from inference import get_model
from train import load_dataset, metrics, normalize, three_way_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DOCS_DIR = os.path.join(BASE_DIR, "docs")

# Game stage from seconds left in regulation. Overtime rows carry the seconds
# left in that OT period (<= 300), so they fall in the last bucket.
STAGES = [("Q1", 2160, 2880), ("Q2", 1440, 2160), ("Q3", 720, 1440),
          ("Q4 + OT", 120, 720), ("Final 2 min", -1, 120)]


def stage_of(seconds: pd.Series) -> pd.Series:
    out = pd.Series("Q1", index=seconds.index)
    for name, lo, hi in STAGES:
        out[(seconds > lo) & (seconds <= hi)] = name
    out[seconds > 2880] = "Q1"
    return out


def main():
    wp = get_model()
    split = wp.meta.get("split", {"test_size": 0.2, "val_size": 0.1, "seed": 42})
    df = load_dataset()
    _, _, test = three_way_split(df, split["test_size"], split["val_size"], split["seed"])

    X = torch.from_numpy(normalize(test, wp.stats))
    wp.model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(wp.model(X)).numpy()
    y = test["label"].values

    overall = metrics(y, probs)
    base_rate = float(y.mean())
    overall["brier_baseline"] = float(np.mean((base_rate - y) ** 2))  # always predict the home-win rate
    overall["brier_skill"] = 1 - overall["brier"] / overall["brier_baseline"]

    # Calibration: 10 equal-width bins of predicted probability
    bins = np.linspace(0, 1, 11)
    which = np.clip(np.digitize(probs, bins) - 1, 0, 9)
    calibration = []
    for b in range(10):
        mask = which == b
        if mask.sum() >= 200:
            calibration.append({"bin": f"{bins[b]:.1f}-{bins[b + 1]:.1f}",
                                "predicted": float(probs[mask].mean()),
                                "observed": float(y[mask].mean()),
                                "n": int(mask.sum())})
    ece = sum(c["n"] * abs(c["predicted"] - c["observed"]) for c in calibration) / len(y)

    stage = stage_of(test["seconds_remaining"]).values
    by_stage = []
    for name, _, _ in STAGES:
        mask = stage == name
        if mask.any():
            m = metrics(y[mask], probs[mask])
            by_stage.append({"stage": name, "n": int(mask.sum()), **{k: round(v, 4) for k, v in m.items()}})

    report = {"test_games": int(test["game_id"].nunique()), "test_rows": len(test),
              "home_win_rate": round(base_rate, 4),
              "overall": {k: round(v, 4) for k, v in overall.items()},
              "expected_calibration_error": round(ece, 4),
              "calibration": calibration, "by_stage": by_stage}
    with open(os.path.join(MODELS_DIR, "eval_metrics.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"[evaluate] {report['test_games']} held-out games, {len(test):,} game moments")
    o = report["overall"]
    print(f"  Brier {o['brier']:.4f} vs {o['brier_baseline']:.4f} baseline "
          f"(skill {o['brier_skill']:.0%})   log loss {o['log_loss']:.4f}   accuracy {o['accuracy']:.1%}")
    print(f"  Expected calibration error: {ece:.3f}  (avg gap between predicted and actual win rate)")
    print("  By game stage:")
    for s in by_stage:
        print(f"    {s['stage']:<12} accuracy {s['accuracy']:.1%}   Brier {s['brier']:.4f}   ({s['n']:,} moments)")

    plot(report)


def plot(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, INK, MUTED, GRID = "#257de0", "#1f1f1f", "#6b6b6b", "#e7e7e7"
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)

    cal = report["calibration"]
    pred = [c["predicted"] for c in cal]
    obs = [c["observed"] for c in cal]
    ax1.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    ax1.text(0.18, 0.36, "perfect calibration", color=MUTED, ha="center", fontsize=9, rotation=0)
    ax1.plot(pred, obs, color=BLUE, lw=2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.5)
    ax1.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted home win probability",
            ylabel="Share of those moments the home team won")
    ax1.set_title(f"Calibration  ·  avg gap {report['expected_calibration_error']:.1%}",
                  loc="left", fontsize=11, fontweight="bold")

    stages = report["by_stage"]
    names = [s["stage"] for s in stages]
    acc = [s["accuracy"] for s in stages]
    bars = ax2.bar(names, acc, color=BLUE, width=0.6)
    for b, a in zip(bars, acc):
        ax2.text(b.get_x() + b.get_width() / 2, a + 0.015, f"{a:.0%}", ha="center", color=INK, fontsize=9)
    ax2.axhline(0.5, color=MUTED, lw=1, ls="--")
    ax2.set(ylim=(0, 1.05), ylabel="Picked the eventual winner")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax2.set_title("Accuracy by game stage  ·  dashed = coin flip", loc="left", fontsize=11, fontweight="bold")

    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))

    o = report["overall"]
    fig.suptitle(f"Held-out test set: {report['test_games']} games  ·  Brier {o['brier']:.3f} "
                 f"(baseline {o['brier_baseline']:.3f})  ·  accuracy {o['accuracy']:.1%}",
                 x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(DOCS_DIR, exist_ok=True)
    out = os.path.join(DOCS_DIR, "model_evaluation.png")
    fig.savefig(out, facecolor="white")
    print(f"[evaluate] Chart -> {out}")


if __name__ == "__main__":
    main()
