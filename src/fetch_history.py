"""
fetch_history.py
----------------
Builds a REAL training set from finished NBA games, using the same live
feed (cdn.nba.com) and the same GameFeatureBuilder that the dashboard uses
for games in progress.

Regular-season game IDs are sequential: 002 + season's 2-digit start year +
5-digit game number, e.g. 0022500001 is the first game of 2025-26. We walk
that range, cache each game's raw JSON under data/raw/live/, and write one
feature row per play-by-play action to data/processed/features.csv,
labelled with whether the home team won.

Usage (needs internet access to cdn.nba.com):
    python src/fetch_history.py --season 2025 --n-games 1230
    python src/train.py --epochs 30
"""
import argparse
import json
import os
import sys
import time

import pandas as pd

from live_feed import (STATUS_FINAL, FeedError, GameFeatureBuilder,
                       fetch_boxscore, fetch_playbyplay)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE_DIR, "data", "raw", "live")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")


def _cached(game_id: str, kind: str, fetch):
    path = os.path.join(CACHE_DIR, f"{kind}_{game_id}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f), True
    data = fetch(game_id, ttl=0)
    with open(path, "w") as f:
        json.dump(data, f)
    return data, False


def features_for_finished_game(box: dict, pbp: dict) -> pd.DataFrame | None:
    game = box["game"]
    if int(game.get("gameStatus", 0)) != STATUS_FINAL:
        return None
    home, away = game["homeTeam"], game["awayTeam"]
    home_pts, away_pts = int(home["score"]), int(away["score"])
    if home_pts == away_pts:
        return None
    label = int(home_pts > away_pts)

    builder = GameFeatureBuilder(home["teamId"], away["teamId"])
    rows = []
    for action in pbp["game"]["actions"]:
        feats = builder.update(action)
        feats.update(game_id=game["gameId"], eventnum=action.get("actionNumber"), label=label)
        rows.append(feats)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=2025,
                        help="start year of the season, e.g. 2025 for 2025-26")
    parser.add_argument("--n-games", type=int, default=1230,
                        help="how many regular-season games to walk (1230 = full season)")
    parser.add_argument("--start", type=int, default=1, help="first game number")
    parser.add_argument("--sleep", type=float, default=0.3,
                        help="seconds between network requests")
    args = parser.parse_args()

    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    yy = args.season % 100
    frames, skipped, misses_in_a_row = [], 0, 0
    for n in range(args.start, args.start + args.n_games):
        gid = f"002{yy:02d}{n:05d}"
        try:
            box, hit1 = _cached(gid, "boxscore", fetch_boxscore)
            pbp, hit2 = _cached(gid, "playbyplay", fetch_playbyplay)
        except FeedError as e:
            skipped += 1
            misses_in_a_row += 1
            print(f"  {gid}: skipped ({e})")
            if misses_in_a_row >= 25:
                print("[fetch_history] 25 games in a row failed: either the NBA is blocking "
                      "this machine or the season has no more games. Stopping.")
                break
            continue
        misses_in_a_row = 0
        df = features_for_finished_game(box, pbp)
        if df is None:
            skipped += 1
            continue
        frames.append(df)
        g = box["game"]
        print(f"  {gid}: {g['awayTeam']['teamTricode']} @ {g['homeTeam']['teamTricode']} "
              f"{g['awayTeam']['score']}-{g['homeTeam']['score']}  ({len(df)} actions)")
        if not (hit1 and hit2):
            time.sleep(args.sleep)

    if not frames:
        print("[fetch_history] No finished games collected.")
        sys.exit(1)

    dataset = pd.concat(frames, ignore_index=True)
    out = os.path.join(PROCESSED_DIR, "features.csv")
    dataset.to_csv(out, index=False)
    with open(os.path.join(PROCESSED_DIR, "features_meta.json"), "w") as f:
        json.dump({"source": "nba_live_cdn", "season": f"{args.season}-{(yy + 1) % 100:02d}",
                   "games": int(dataset["game_id"].nunique()), "rows": len(dataset)}, f, indent=2)
    print(f"[fetch_history] {dataset['game_id'].nunique()} games, {len(dataset)} rows -> {out} "
          f"({skipped} skipped)")


if __name__ == "__main__":
    main()
