"""
live_feed.py
------------
Real NBA data from the NBA's live-data CDN (cdn.nba.com), the same feed
behind `nba_api.live.nba.endpoints`, plus the feature builder that turns
its play-by-play "actions" into model inputs.

One feature builder, used in two places:
    - training  (fetch_history.py replays finished games through it)
    - serving   (serve.py feeds it actions from games in progress)
so the model sees features computed exactly the same way at training time
and at prediction time (no training/serving skew).

Endpoints used (all public JSON, no API key):
    scoreboard/todaysScoreboard_00.json      today's games + status
    boxscore/boxscore_<gameId>.json          teams, score, game status
    playbyplay/playbyplay_<gameId>.json      every action so far
"""
import re
import threading
import time

import requests

CDN_BASE = "https://cdn.nba.com/static/json/liveData"
# cdn.nba.com rejects most non-browser requests with 403. A current Firefox
# User-Agent plus the www.nba.com Referer is accepted (the same fix nba_api
# shipped in v1.11.6). A Chrome User-Agent is refused unless Chrome's
# Sec-Ch-Ua client-hint headers are sent too. Bump the Firefox version if
# 403s return.
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:158.0) Gecko/20100101 Firefox/158.0",
    "Referer": "https://www.nba.com/",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
}

REGULATION_PERIOD_SEC = 12 * 60
OT_PERIOD_SEC = 5 * 60

# gameStatus codes used by the NBA feed
STATUS_SCHEDULED, STATUS_LIVE, STATUS_FINAL = 1, 2, 3


# ---------------------------------------------------------------------------
# HTTP with a small shared cache, so many dashboard viewers watching the same
# game share one request to the NBA every few seconds.
# ---------------------------------------------------------------------------
_cache: dict = {}
_cache_lock = threading.Lock()


class FeedError(RuntimeError):
    pass


def _get_json(url: str, ttl: float, timeout: float = 10.0):
    now = time.time()
    with _cache_lock:
        hit = _cache.get(url)
        if hit and now - hit[0] < ttl:
            return hit[1]
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
    except requests.RequestException as e:
        raise FeedError(f"could not reach the NBA feed ({e.__class__.__name__})") from e
    if resp.status_code == 403 or resp.status_code == 404:
        # The CDN answers 403/404 for games that have not started or don't exist.
        raise FeedError(f"no data yet (HTTP {resp.status_code})")
    if resp.status_code != 200:
        raise FeedError(f"NBA feed returned HTTP {resp.status_code}")
    try:
        data = resp.json()
    except ValueError as e:
        # Akamai sometimes answers 200 with an HTML "Access Denied" or challenge
        # page instead of JSON. Report it as a feed error instead of crashing.
        snippet = resp.text[:120].replace("\n", " ")
        raise FeedError(f"NBA feed sent non-JSON ({resp.headers.get('Content-Type')}): {snippet}") from e
    with _cache_lock:
        _cache[url] = (now, data)
    return data


def fetch_scoreboard(ttl: float = 15.0) -> dict:
    return _get_json(f"{CDN_BASE}/scoreboard/todaysScoreboard_00.json", ttl)


def fetch_boxscore(game_id: str, ttl: float = 4.0) -> dict:
    return _get_json(f"{CDN_BASE}/boxscore/boxscore_{game_id}.json", ttl)


def fetch_playbyplay(game_id: str, ttl: float = 4.0) -> dict:
    return _get_json(f"{CDN_BASE}/playbyplay/playbyplay_{game_id}.json", ttl)


SCHEDULE_URL = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"


def _todays_games_from_schedule() -> dict:
    """Fallback when the live scoreboard is blocked: today's game ids from the
    season schedule, with status/score filled in from each live boxscore."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    today = datetime.now(ZoneInfo("America/New_York")).strftime("%m/%d/%Y")
    sched = _get_json(SCHEDULE_URL, ttl=3600)["leagueSchedule"]["gameDates"]
    day = next((d for d in sched if d.get("gameDate", "").startswith(today)), None)
    games = []
    for g in (day or {}).get("games", []):
        row = {
            "game_id": g["gameId"],
            "home": g["homeTeam"]["teamTricode"],
            "away": g["awayTeam"]["teamTricode"],
            "home_pts": 0, "away_pts": 0,
            "status": int(g.get("gameStatus", STATUS_SCHEDULED)),
            "status_text": (g.get("gameStatusText") or "").strip(),
        }
        try:
            box = fetch_boxscore(g["gameId"])["game"]
            row.update(home_pts=int(box["homeTeam"].get("score") or 0),
                       away_pts=int(box["awayTeam"].get("score") or 0),
                       status=int(box.get("gameStatus", row["status"])),
                       status_text=(box.get("gameStatusText") or "").strip())
        except (FeedError, KeyError):
            pass  # not started yet, or boxscore blocked: keep schedule info
        games.append(row)
    return {"date": today, "games": games, "source": "schedule"}


def todays_games() -> dict:
    """Today's slate in a compact shape the dashboard can use directly."""
    try:
        sb = fetch_scoreboard()["scoreboard"]
    except (FeedError, KeyError, TypeError):
        return _todays_games_from_schedule()
    games = []
    for g in sb.get("games", []):
        games.append({
            "game_id": g["gameId"],
            "home": g["homeTeam"]["teamTricode"],
            "away": g["awayTeam"]["teamTricode"],
            "home_pts": int(g["homeTeam"].get("score") or 0),
            "away_pts": int(g["awayTeam"].get("score") or 0),
            "status": int(g.get("gameStatus", STATUS_SCHEDULED)),
            "status_text": (g.get("gameStatusText") or "").strip(),
        })
    return {"date": sb.get("gameDate"), "games": games}


# ---------------------------------------------------------------------------
# Feature engineering on live-feed actions
# ---------------------------------------------------------------------------
_CLOCK_RE = re.compile(r"PT(?:(\d+)M)?(?:([\d.]+)S)?")


def clock_to_seconds(clock: str) -> float:
    """'PT11M42.00S' -> 702.0 (seconds left in the period)."""
    m = _CLOCK_RE.fullmatch(clock or "")
    if not m:
        return 0.0
    return int(m.group(1) or 0) * 60 + float(m.group(2) or 0)


def clock_display(clock: str) -> str:
    secs = clock_to_seconds(clock)
    if secs < 60 and secs % 1:
        return f"{secs:.1f}"  # under a minute the NBA shows tenths, e.g. 24.3
    return f"{int(secs // 60)}:{int(secs % 60):02d}"


def game_seconds_remaining(period: int, clock: str) -> float:
    """Seconds left in the game. In overtime, seconds left in that OT period
    (same convention as features.py / the training data)."""
    left = clock_to_seconds(clock)
    if period <= 4:
        return left + (4 - period) * REGULATION_PERIOD_SEC
    return left


def _counts_as_team_foul(action: dict) -> bool:
    """NBA team fouls: personal/shooting/loose-ball etc. count; offensive
    fouls and technicals (incl. defensive 3 seconds) do not."""
    if action.get("actionType") != "foul":
        return False
    sub = (action.get("subType") or "").lower()
    return not ("offensive" in sub or "technical" in sub or "defensive 3" in sub)


class GameFeatureBuilder:
    """
    Feed it actions in order; get back the model's feature dict plus a
    display payload for each one. Tracks the running state the model needs:
    score margin, possession, and team fouls per period (with the NBA's
    bonus rules: 5th team foul in a quarter, 4th in an overtime, or the 2nd
    in the last two minutes of any period).
    """

    def __init__(self, home_team_id: int, away_team_id: int):
        self.home_id = int(home_team_id)
        self.away_id = int(away_team_id)
        self.period = 1
        self.score_home = 0
        self.score_away = 0
        self.possession_home = 1
        self._reset_fouls()

    def _reset_fouls(self):
        self.fouls = {self.home_id: 0, self.away_id: 0}
        self.fouls_last2 = {self.home_id: 0, self.away_id: 0}

    def _in_bonus(self, fouling_team: int) -> int:
        limit = 5 if self.period <= 4 else 4
        return int(self.fouls[fouling_team] >= limit or self.fouls_last2[fouling_team] >= 2)

    def update(self, action: dict):
        period = int(action.get("period") or self.period)
        if period != self.period:
            self.period = period
            self._reset_fouls()

        # The feed carries the running score on every action (as strings).
        try:
            self.score_home = int(action.get("scoreHome") or self.score_home)
            self.score_away = int(action.get("scoreAway") or self.score_away)
        except ValueError:
            pass

        poss = int(action.get("possession") or 0)
        if poss == self.home_id:
            self.possession_home = 1
        elif poss == self.away_id:
            self.possession_home = 0

        clock = action.get("clock") or "PT00M00.00S"
        if _counts_as_team_foul(action):
            team = int(action.get("teamId") or 0)
            if team in self.fouls:
                self.fouls[team] += 1
                if clock_to_seconds(clock) <= 120:
                    self.fouls_last2[team] += 1

        features = {
            "score_diff": self.score_home - self.score_away,
            "seconds_remaining": game_seconds_remaining(self.period, clock),
            "possession_home": self.possession_home,
            "home_fouls": self.fouls[self.home_id],
            "away_fouls": self.fouls[self.away_id],
            "home_bonus": self._in_bonus(self.home_id),
            "away_bonus": self._in_bonus(self.away_id),
        }
        return features

    @staticmethod
    def describe(action: dict) -> str:
        desc = action.get("description") or action.get("actionType", "")
        tri = action.get("teamTricode")
        return f"{tri} {desc}" if tri and not desc.startswith(tri) else desc


def period_label(period: int) -> str:
    return f"Q{period}" if period <= 4 else ("OT" if period == 5 else f"{period - 4}OT")
