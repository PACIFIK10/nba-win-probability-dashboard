"""
train.py
--------
Trains the WinProbabilityNet on data/processed/features.csv and saves the
weights + feature scaler to models/.

Games are split three ways, never splitting a single game across sets:
    train (72%)       fits the weights
    validation (8%)   picks the best epoch (early stopping)
    test (20%)        untouched until the end; evaluate.py reports on it
Holding the test games out of early stopping keeps the reported metrics
honest: the epoch was not chosen by looking at them.

Usage:
    python src/train.py
    python src/evaluate.py
"""
import argparse
import copy
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import GroupShuffleSplit

from model import FEATURE_COLUMNS, WinProbabilityNet

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_dataset(path: str = None):
    path = path or os.path.join(PROCESSED_DIR, "features.csv")
    return pd.read_csv(path)


def split_by_game(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    a_idx, b_idx = next(splitter.split(df, groups=df["game_id"]))
    return df.iloc[a_idx].reset_index(drop=True), df.iloc[b_idx].reset_index(drop=True)


def three_way_split(df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.1, seed: int = 42):
    """train / validation / test, grouped by game. evaluate.py calls this with
    the same arguments to recover exactly the same test games."""
    rest, test = split_by_game(df, test_size=test_size, seed=seed)
    train, val = split_by_game(rest, test_size=val_size, seed=seed + 1)
    return train, val, test


def compute_norm_stats(df: pd.DataFrame) -> dict:
    return {col: {"mean": float(df[col].mean()), "std": float(df[col].std() or 1.0)}
            for col in FEATURE_COLUMNS}


def normalize(df: pd.DataFrame, stats: dict) -> np.ndarray:
    cols = []
    for col in FEATURE_COLUMNS:
        mean, std = stats[col]["mean"], stats[col]["std"]
        cols.append(((df[col] - mean) / (std if std != 0 else 1.0)).values)
    return np.stack(cols, axis=1).astype(np.float32)


def metrics(y_true, probs) -> dict:
    probs = np.clip(probs, 1e-6, 1 - 1e-6)
    return {"accuracy": float(accuracy_score(y_true, (probs > 0.5).astype(int))),
            "log_loss": float(log_loss(y_true, probs, labels=[0, 1])),
            "brier": float(brier_score_loss(y_true, probs))}


def predict(model, X: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(X)).cpu().numpy()


def train(args):
    torch.manual_seed(args.seed)
    df = load_dataset()
    train_df, val_df, test_df = three_way_split(df, args.test_size, args.val_size, args.seed)
    print(f"[train] games: {train_df.game_id.nunique()} train / {val_df.game_id.nunique()} "
          f"validation / {test_df.game_id.nunique()} test (held out)")

    norm_stats = compute_norm_stats(train_df)
    X_train = torch.from_numpy(normalize(train_df, norm_stats))
    y_train = torch.from_numpy(train_df["label"].values.astype(np.float32))
    X_val = torch.from_numpy(normalize(val_df, norm_stats))
    y_val = val_df["label"].values

    model = WinProbabilityNet(n_features=len(FEATURE_COLUMNS), hidden=args.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss()

    best = {"log_loss": float("inf")}
    best_state, best_epoch, epochs_without_gain = None, 0, 0
    n = len(X_train)
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            optimizer.zero_grad()
            loss = criterion(model(X_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
        epoch_loss /= n

        m = metrics(y_val, predict(model, X_val))
        improved = m["log_loss"] < best["log_loss"] - 1e-4
        if improved:
            best, best_state, best_epoch, epochs_without_gain = m, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            epochs_without_gain += 1
        print(f"epoch {epoch:3d}/{args.epochs}  train_loss={epoch_loss:.4f}  "
              f"val_acc={m['accuracy']:.4f}  val_logloss={m['log_loss']:.4f}  "
              f"val_brier={m['brier']:.4f}{'  *best' if improved else ''}")
        if epochs_without_gain >= args.patience:
            print(f"[train] No validation improvement for {args.patience} epochs; stopping.")
            break

    print(f"[train] Keeping epoch {best_epoch}: val_logloss={best['log_loss']:.4f} "
          f"val_brier={best['brier']:.4f}")

    meta_path = os.path.join(PROCESSED_DIR, "features_meta.json")
    trained_on = {"source": "synthetic", "games": int(df["game_id"].nunique())}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            trained_on = json.load(f)

    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.save(best_state, os.path.join(MODELS_DIR, "win_probability_net.pt"))
    with open(os.path.join(MODELS_DIR, "norm_stats.json"), "w") as f:
        json.dump({"feature_columns": FEATURE_COLUMNS, "stats": norm_stats,
                   "hidden": args.hidden,
                   "trained_on": trained_on,
                   "best_epoch": best_epoch,
                   "split": {"test_size": args.test_size, "val_size": args.val_size,
                             "seed": args.seed},
                   "val_metrics": {k: round(v, 4) for k, v in best.items()}}, f, indent=2)

    print(f"[train] Saved model -> {MODELS_DIR}/win_probability_net.pt")
    print(f"[train] Saved norm stats -> {MODELS_DIR}/norm_stats.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40, help="upper bound; early stopping usually ends sooner")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
