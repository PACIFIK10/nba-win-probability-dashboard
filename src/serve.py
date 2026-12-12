"""
serve.py
--------
The "SERVER" (flask, serve predictions) + "LIVE" (websocket, real-time
dashboard) layers of the tech stack.

Two ways to feed it live games:

1. REPLAY MODE (default, works fully offline): picks a game out of
   data/raw/play_by_play.csv and replays its events over a WebSocket,
   computing win probability at each event, paced with a short delay so
   it feels like a live broadcast. This is what the bundled dashboard
   uses out of the box.

2. LIVE MODE: today's real NBA games from the NBA live-data CDN
   (`live_feed.py`). The server polls each game's play-by-play every few
   seconds, runs new actions through the same feature builder used for
   training, and pushes a win probability per action over the WebSocket.

Run:
    python src/serve.py
Then open http://localhost:5000
"""
import json
import os
import time

from flask import Flask, jsonify, render_template
from flask_sock import Sock

import pandas as pd

from features import build_features_for_game
from inference import get_model
import live_feed
from live_feed import FeedError, GameFeatureBuilder

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)
sock = Sock(app)

_pbp_cache = None
_labels_cache = None


def load_data():
    global _pbp_cache, _labels_cache
    if _pbp_cache is None:
        pbp_path = os.path.join(RAW_DIR, "play_by_play.csv")
        labels_path = os.path.join(RAW_DIR, "game_labels.csv")
        if not os.path.exists(pbp_path):
            raise FileNotFoundError(
                "No play-by-play data found. Run `python src/generate_synthetic_data.py` "
                "(offline demo) or `python src/fetch_data.py` (real nba_api data) first."
            )
        _pbp_cache = pd.read_csv(pbp_path)
        _labels_cache = pd.read_csv(labels_path).set_index("GAME_ID")
    return _pbp_cache, _labels_cache


@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/api/games")
def api_games():
    pbp, labels = load_data()
    games = []
    for game_id, row in labels.iterrows():
        games.append({
            "game_id": game_id,
            "home": str(row["HOME_TEAM_ID"]),
            "away": str(row["AWAY_TEAM_ID"]),
            "home_pts": int(row["HOME_PTS"]),
            "away_pts": int(row["AWAY_PTS"]),
        })
    return jsonify(games)


@app.route("/api/predict/<path:score_diff>/<seconds_remaining>/<possession_home>/<home_fouls>/<away_fouls>")
def api_predict(score_diff, seconds_remaining, possession_home, home_fouls, away_fouls):
    """Simple GET-based prediction endpoint for manual testing / curl."""
    model = get_model()
    home_fouls = int(home_fouls)
    away_fouls = int(away_fouls)
    features = {
        "score_diff": float(score_diff),
        "seconds_remaining": float(seconds_remaining),
        "possession_home": int(possession_home),
        "home_fouls": home_fouls,
        "away_fouls": away_fouls,
        "home_bonus": int(home_fouls >= 5),
        "away_bonus": int(away_fouls >= 5),
    }
    prob = model.predict(features)
    return jsonify({"home_win_probability": prob, "features": features})


@sock.route("/ws/live/<game_id>")
def ws_live(ws, game_id):
    """
    Replays one game's play-by-play in real time, pushing a JSON message
    per event: {period, clock, score_diff, home_fouls, away_fouls,
    win_prob, event_desc}.
    """
    pbp, labels = load_data()
    model = get_model()

    game_df = pbp[pbp["GAME_ID"].astype(str) == str(game_id)]
    if game_df.empty:
        # try numeric match (synthetic IDs are strings like SYN00001)
        game_df = pbp[pbp["GAME_ID"] == game_id]
    if game_df.empty:
        ws.send(json.dumps({"error": f"game {game_id} not found"}))
        return

    label_row = labels.loc[game_id] if game_id in labels.index else None
    home_win = int(label_row["HOME_WIN"]) if label_row is not None else None

    feats = build_features_for_game(game_df, home_win or 0)
    game_df = game_df.sort_values("EVENTNUM").reset_index(drop=True)

    speed = 0.05  # seconds between events; tune for demo pacing

    for i, feat_row in feats.iterrows():
        ev = game_df.iloc[i]
        feature_dict = {col: feat_row[col] for col in
                         ["score_diff", "seconds_remaining", "possession_home",
                          "home_fouls", "away_fouls", "home_bonus", "away_bonus"]}
        prob = model.predict(feature_dict)

        desc = ev.get("HOMEDESCRIPTION")
        if not isinstance(desc, str):
            desc = ev.get("VISITORDESCRIPTION")
        if not isinstance(desc, str):
            desc = ev.get("NEUTRALDESCRIPTION") or ""

        payload = {
            "period": int(ev["PERIOD"]),
            "clock": ev.get("PCTIMESTRING", ""),
            "score_diff": int(feature_dict["score_diff"]),
            "home_fouls": int(feature_dict["home_fouls"]),
            "away_fouls": int(feature_dict["away_fouls"]),
            "possession_home": int(feature_dict["possession_home"]),
            "home_win_probability": round(prob, 4),
            "event": desc,
            "final": bool(i == len(feats) - 1),
        }
        try:
            ws.send(json.dumps(payload))
        except Exception:
            break
        time.sleep(speed)


LIVE_POLL_SECONDS = 5
PREGAME_POLL_SECONDS = 30


@app.route("/api/live/games")
def api_live_games():
    """Today's NBA slate (scheduled, in progress and final)."""
    try:
        return jsonify(live_feed.todays_games())
    except FeedError as e:
        app.logger.warning("live games feed error: %s", e)
        return jsonify({"date": None, "games": [], "error": str(e)}), 502
    except Exception as e:  # never 500 the dropdown; show the reason instead
        app.logger.exception("live games failed")
        return jsonify({"date": None, "games": [], "error": f"{e.__class__.__name__}: {e}"}), 502


@app.route("/api/model-info")
def api_model_info():
    model = get_model()
    test = None
    eval_path = os.path.join(BASE_DIR, "models", "eval_metrics.json")
    if os.path.exists(eval_path):
        with open(eval_path) as f:
            ev = json.load(f)
        test = {**ev["overall"], "games": ev["test_games"],
                "calibration_error": ev["expected_calibration_error"]}
    return jsonify({"trained_on": model.meta.get("trained_on", {"source": "unknown"}),
                    "val_metrics": model.meta.get("val_metrics"),
                    "test_metrics": test})


def _live_payload(action, feats, prob):
    return {
        "action_number": action.get("actionNumber"),
        "period": int(action.get("period") or 1),
        "period_label": live_feed.period_label(int(action.get("period") or 1)),
        "clock": live_feed.clock_display(action.get("clock")),
        "score_diff": int(feats["score_diff"]),
        "home_fouls": int(feats["home_fouls"]),
        "away_fouls": int(feats["away_fouls"]),
        "home_bonus": int(feats["home_bonus"]),
        "away_bonus": int(feats["away_bonus"]),
        "possession_home": int(feats["possession_home"]),
        "home_win_probability": round(prob, 4),
        "event": GameFeatureBuilder.describe(action),
    }


@sock.route("/ws/nba/<game_id>")
def ws_nba_live(ws, game_id):
    """
    Streams a real NBA game. On connect, sends everything that has happened
    so far as one "history" message (so the chart fills in at once), then
    polls the NBA feed and pushes each new action as it happens. Works for
    games in progress, finished games (full history, then final) and
    scheduled games (waits for tip-off).
    """
    model = get_model()
    builder = None
    last_action = 0
    sent_pregame = False

    def send(obj):
        ws.send(json.dumps(obj))

    try:
        while True:
            try:
                box = live_feed.fetch_boxscore(game_id)["game"]
            except FeedError as e:
                # Before tip-off the boxscore file often doesn't exist yet.
                if not sent_pregame:
                    send({"type": "pregame", "status_text": "Waiting for tip-off", "detail": str(e)})
                    sent_pregame = True
                time.sleep(PREGAME_POLL_SECONDS)
                continue

            status = int(box.get("gameStatus", 1))
            home, away = box["homeTeam"], box["awayTeam"]
            if builder is None:
                builder = GameFeatureBuilder(home["teamId"], away["teamId"])
                send({"type": "meta", "home": home["teamTricode"], "away": away["teamTricode"],
                      "status": status, "status_text": box.get("gameStatusText", "")})

            if status == live_feed.STATUS_SCHEDULED:
                if not sent_pregame:
                    send({"type": "pregame", "status_text": box.get("gameStatusText", "Scheduled")})
                    sent_pregame = True
                time.sleep(PREGAME_POLL_SECONDS)
                continue

            try:
                actions = live_feed.fetch_playbyplay(game_id)["game"]["actions"]
            except FeedError as e:
                send({"type": "warning", "message": f"feed hiccup: {e}; retrying"})
                time.sleep(LIVE_POLL_SECONDS)
                continue

            new = [a for a in actions if int(a.get("actionNumber", 0)) > last_action]
            batch = []
            for action in sorted(new, key=lambda a: int(a.get("actionNumber", 0))):
                feats = builder.update(action)
                prob = model.predict(feats)
                payload = _live_payload(action, feats, prob)
                payload["home_score"] = builder.score_home
                payload["away_score"] = builder.score_away
                batch.append(payload)
                last_action = int(action.get("actionNumber", last_action))

            is_final = status == live_feed.STATUS_FINAL
            if batch:
                send({"type": "history" if len(batch) > 1 else "event",
                      "events": batch, "status_text": box.get("gameStatusText", "")})
            if is_final:
                send({"type": "final", "home_score": int(home.get("score") or 0),
                      "away_score": int(away.get("score") or 0)})
                return
            time.sleep(LIVE_POLL_SECONDS)
    except Exception as e:
        # Usually the viewer closed the tab; log anything else for debugging.
        app.logger.info("live stream for %s ended: %r", game_id, e)
        return


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
