# NBA Live Win Probability Dashboard

Built a full-stack machine learning app that predicts a live win probability for NBA games as they happen, streaming today's real games straight from the NBA's live data feed. A PyTorch neural network, trained on real play-by-play data (score differential, time remaining, possession, and fouls) from the NBA's official API, serves predictions through a Flask backend. A WebSocket connection pushes updated probabilities to a React-style dashboard in real time, so the win percentage shifts with every shot, foul, and turnover, just like the live odds you'd see on a sports broadcast.

**Tech stack:** `nba_api` (play-by-play logs) → `pandas` (feature pipeline)
→ `PyTorch` (neural network) → `Flask` (serving) → `WebSocket` (real-time
push to the dashboard).

<img width="780" height="852" alt="image" src="https://github.com/user-attachments/assets/1e6da7cd-cbf3-4cf3-be1c-b90e1239ac4f" />

## How it works

1. **Data** — `src/fetch_history.py` walks finished games on the NBA
   live-data CDN (the feed behind `nba_api.live`) and caches each game's box
   score and play-by-play. The current model is trained on 1,555 games from
   the 2025-26 and 2026-27 seasons (about 900,000 in-game moments).
2. **Features** — `src/live_feed.py` holds one `GameFeatureBuilder` that
   turns each play-by-play action into a snapshot of 4 signals: score
   differential, seconds remaining, possession, and team fouls (with the
   NBA's real bonus rules: offensive fouls and technicals excluded, reset
   each period, last-two-minutes rule). The same builder produces the
   training rows and the live features, so the model sees identical inputs
   in training and in production.
3. **Model** — `src/model.py` / `src/train.py` train a small feedforward
   neural network (PyTorch) that maps a game snapshot to a home win
   probability. Games are split 72 / 8 / 20 into train, validation and test,
   never splitting one game across sets; early stopping picks the epoch on
   validation games, so the test games stay untouched until evaluation.
4. **Serving** — `src/serve.py` is a Flask app that loads the trained
   model and exposes:
   - `GET /api/live/games` — today's NBA slate (scheduled, live, final)
   - `WS /ws/nba/<game_id>` — streams a real game: everything so far on
     connect, then each new action within seconds, polled from the NBA feed
     and shared across viewers through a short cache
   - `GET /api/model-info` — what data the deployed model was trained on
     and its validation metrics
   - `GET /api/games` — list of demo games available to replay
   - `GET /api/predict/<score_diff>/<seconds_remaining>/<possession_home>/<home_fouls>/<away_fouls>` — one-off prediction
   - `WS /ws/live/<game_id>` — replays a demo game event-by-event
5. **Dashboard** — `templates/dashboard.html` + `static/dashboard.js`
   list today's games (live first) alongside demo replays, and render a
   live-updating probability chart, scoreboard, foul/bonus tracker, and
   play-by-play log (Chart.js).

Deployed on [Render](https://render.com), served with `gunicorn` and the
`gevent` worker so the WebSocket route stays responsive under a real
production server rather than Flask's development server.

## Model evaluation

`src/evaluate.py` scores the model on 311 held-out test games (179,656 game
moments) that played no part in training or in choosing the epoch.

![Calibration curve and accuracy by game stage](docs/model_evaluation.png)

| Metric | Model | Baseline (always predict the home-win rate) |
|---|---|---|
| Brier score | **0.170** | 0.250 |
| Log loss | 0.495 | 0.693 |
| Accuracy | 73.2% | 51.8% |
| Avg. calibration gap | 2.1% | |

- **Gets sharper as the game goes on:** accuracy rises from 61% in the first
  quarter to 86% in the fourth and 92% in the final two minutes, where the
  remaining uncertainty is mostly genuinely close games.
- **Well calibrated overall, overconfident on home favorites:** predictions
  below 55% track actual win rates closely; above that, the home team wins
  somewhat less often than predicted (about 68% at a predicted 75%),
  consistent with home-court advantage varying across seasons while the model
  learns a single average.
- **Sample size caveat:** the moments come from 311 games, so there are 311
  independent outcomes; per-bin calibration estimates are correspondingly
  noisy.
- **Limitations and next steps:** the model sees only game state, not team
  strength, so it treats a lead by the best team and the worst team the same.
  Adding pre-game team ratings and post-hoc calibration (isotonic or Platt
  scaling) are the natural next improvements.

## Project structure

```
nba-win-probability-dashboard/
├── data/
│   ├── raw/            # play_by_play.csv, game_labels.csv
│   └── processed/      # features.csv
├── models/              # win_probability_net.pt, norm_stats.json, eval_metrics.json
├── docs/                # model_evaluation.png
├── src/
│   ├── live_feed.py             # NBA live feed client + shared feature builder
│   ├── fetch_history.py         # real training set from finished games
│   ├── fetch_data.py            # nba_api stats.nba.com data pull (legacy)
│   ├── generate_synthetic_data.py  # offline stand-in, same schema
│   ├── features.py              # event -> feature-row engineering
│   ├── model.py                 # PyTorch WinProbabilityNet
│   ├── train.py                 # train/val/test split, training, early stopping
│   ├── evaluate.py              # held-out test metrics + calibration chart
│   ├── inference.py             # load model, predict(features) -> prob
│   └── serve.py                 # Flask app + live and replay WebSocket streams
├── templates/dashboard.html
├── static/{style.css,dashboard.js}
└── requirements.txt
```
