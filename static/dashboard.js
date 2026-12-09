const gameSelect = document.getElementById("game-select");
const startBtn = document.getElementById("start-btn");
const statusPill = document.getElementById("status-pill");
const homeLabel = document.getElementById("home-label");
const awayLabel = document.getElementById("away-label");
const homeProb = document.getElementById("home-prob");
const awayProb = document.getElementById("away-prob");
const clockEl = document.getElementById("clock");
const scorelineEl = document.getElementById("scoreline");
const scoreDiffEl = document.getElementById("score-diff");
const possessionEl = document.getElementById("possession");
const homeFoulsEl = document.getElementById("home-fouls");
const awayFoulsEl = document.getElementById("away-fouls");
const homeBonusEl = document.getElementById("home-bonus");
const awayBonusEl = document.getElementById("away-bonus");
const eventLog = document.getElementById("event-log");
const bgLogoHome = document.getElementById("bg-logo-home");
const bgLogoAway = document.getElementById("bg-logo-away");
const modelBadge = document.getElementById("model-badge");

let chart;
let ws;
let liveGames = [];
let demoGames = [];

// Official NBA team IDs, used to build logo URLs off the NBA's own CDN.
const TEAM_IDS = {
  ATL: 1610612737, BOS: 1610612738, CLE: 1610612739, NOP: 1610612740,
  CHI: 1610612741, DAL: 1610612742, DEN: 1610612743, GSW: 1610612744,
  HOU: 1610612745, LAC: 1610612746, LAL: 1610612747, MIA: 1610612748,
  MIL: 1610612749, MIN: 1610612750, BKN: 1610612751, NYK: 1610612752,
  ORL: 1610612753, IND: 1610612754, PHI: 1610612755, PHX: 1610612756,
  POR: 1610612757, SAC: 1610612758, SAS: 1610612759, OKC: 1610612760,
  TOR: 1610612761, UTA: 1610612762, MEM: 1610612763, WAS: 1610612764,
  DET: 1610612765, CHA: 1610612766,
};

function teamLogoUrl(teamValue) {
  if (!teamValue) return null;
  const teamId = /^\d+$/.test(teamValue) ? teamValue : TEAM_IDS[teamValue];
  if (!teamId) return null;
  return `https://cdn.nba.com/logos/nba/${teamId}/global/L/logo.svg`;
}

function setBackgroundLogos(homeValue, awayValue) {
  const homeUrl = teamLogoUrl(homeValue);
  const awayUrl = teamLogoUrl(awayValue);
  bgLogoHome.style.backgroundImage = homeUrl ? `url("${homeUrl}")` : "none";
  bgLogoAway.style.backgroundImage = awayUrl ? `url("${awayUrl}")` : "none";
}

function setStatus(text, cls) {
  statusPill.textContent = text;
  statusPill.classList.remove("live", "pregame");
  if (cls) statusPill.classList.add(cls);
}

function initChart() {
  const ctx = document.getElementById("prob-chart").getContext("2d");
  chart = new Chart(ctx, {
    type: "line",
    data: {
      labels: [],
      datasets: [{
        label: "Home win probability",
        data: [],
        borderColor: "#f0563a",
        backgroundColor: "rgba(240,86,58,0.12)",
        fill: true,
        tension: 0.25,
        pointRadius: 0,
        borderWidth: 2,
      }],
    },
    options: {
      responsive: true,
      animation: false,
      scales: {
        y: { min: 0, max: 1, ticks: { color: "#8a92a6", callback: v => `${Math.round(v * 100)}%` }, grid: { color: "#232838" } },
        x: { ticks: { display: false }, grid: { display: false } },
      },
      plugins: { legend: { display: false } },
    },
  });
}

// ---------------------------------------------------------------- games list
function liveOptionLabel(g) {
  const score = g.status > 1 ? ` ${g.away_pts}-${g.home_pts}` : "";
  return `${g.away} @ ${g.home}${score} · ${g.status_text}`;
}

async function loadGames() {
  const previous = gameSelect.value;
  const [liveRes, demoRes] = await Promise.allSettled([
    fetch("/api/live/games").then(r => r.json()),
    fetch("/api/games").then(r => r.json()),
  ]);
  liveGames = liveRes.status === "fulfilled" ? (liveRes.value.games || []) : [];
  demoGames = demoRes.status === "fulfilled" && Array.isArray(demoRes.value) ? demoRes.value : [];

  // In-progress games first, then upcoming, then finished.
  const order = { 2: 0, 1: 1, 3: 2 };
  liveGames.sort((a, b) => order[a.status] - order[b.status]);

  const liveHeader = liveGames.length
    ? `Today's NBA games`
    : `Today's NBA games (none found${liveRes.value?.error ? " – feed unreachable" : ""})`;
  gameSelect.innerHTML =
    `<optgroup label="${liveHeader}">` +
    liveGames.map(g => `<option value="live:${g.game_id}">${liveOptionLabel(g)}</option>`).join("") +
    `</optgroup><optgroup label="Demo replays (simulated games)">` +
    demoGames.map(g => `<option value="demo:${g.game_id}">${g.away} @ ${g.home} (final ${g.away_pts}-${g.home_pts})</option>`).join("") +
    `</optgroup>`;

  if (previous && [...gameSelect.options].some(o => o.value === previous)) gameSelect.value = previous;
  onSelectionChange();
}

function selectedGame() {
  const [kind, id] = gameSelect.value.split(":");
  const list = kind === "live" ? liveGames : demoGames;
  return { kind, game: list.find(g => g.game_id === id) };
}

function onSelectionChange() {
  const { kind, game } = selectedGame();
  if (!game) return;
  setBackgroundLogos(game.home, game.away);
  startBtn.textContent = kind === "live"
    ? (game.status === 3 ? "▶ Show Game" : "▶ Watch Live")
    : "▶ Start Replay";
}

async function loadModelInfo() {
  try {
    const info = await (await fetch("/api/model-info")).json();
    const t = info.trained_on || {};
    if (t.source === "synthetic") {
      modelBadge.textContent = `Model trained on ${t.games || "?"} simulated games: retrain on real games before trusting live numbers.`;
      modelBadge.classList.add("warn");
    } else {
      const m = info.test_metrics;
      modelBadge.textContent = `Model trained on ${t.games} real games (${t.season || "NBA"} seasons)` +
        (m ? ` · on ${m.games} held-out games: Brier ${m.brier.toFixed(3)}, accuracy ${(m.accuracy * 100).toFixed(1)}%` : "");
    }
  } catch (_) { /* badge is optional */ }
}

// ---------------------------------------------------------------- rendering
function resetUI(home, away) {
  homeLabel.textContent = home;
  awayLabel.textContent = away;
  setBackgroundLogos(home, away);
  homeProb.textContent = "50%";
  awayProb.textContent = "50%";
  clockEl.textContent = "12:00 · Q1";
  scorelineEl.textContent = "";
  scoreDiffEl.textContent = "0";
  possessionEl.textContent = "—";
  homeFoulsEl.textContent = "0";
  awayFoulsEl.textContent = "0";
  homeBonusEl.textContent = "";
  awayBonusEl.textContent = "";
  eventLog.innerHTML = "";
  chart.data.labels = [];
  chart.data.datasets[0].data = [];
  chart.update();
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

// Applies one event payload (same shape for replay and live; live adds
// scores, period_label and bonus flags). `redraw=false` for bulk history.
function applyEvent(d, home, away, redraw = true) {
  const hp = d.home_win_probability;
  homeProb.textContent = `${Math.round(hp * 100)}%`;
  awayProb.textContent = `${Math.round((1 - hp) * 100)}%`;
  const per = d.period_label || `Q${d.period}`;
  clockEl.textContent = `${d.clock || "0:00"} · ${per}`;
  if (d.home_score !== undefined) scorelineEl.textContent = `${away} ${d.away_score} – ${d.home_score} ${home}`;
  scoreDiffEl.textContent = d.score_diff > 0 ? `+${d.score_diff} ${home}` : d.score_diff < 0 ? `+${-d.score_diff} ${away}` : "TIED";
  possessionEl.textContent = d.possession_home ? `⬤ ${home} ball` : `⬤ ${away} ball`;
  homeFoulsEl.textContent = d.home_fouls;
  awayFoulsEl.textContent = d.away_fouls;
  const hb = d.home_bonus !== undefined ? d.home_bonus : d.home_fouls >= 5;
  const ab = d.away_bonus !== undefined ? d.away_bonus : d.away_fouls >= 5;
  // "Bonus" is shown next to the team that has committed enough fouls.
  homeBonusEl.textContent = hb ? "BONUS" : "";
  awayBonusEl.textContent = ab ? "BONUS" : "";

  chart.data.labels.push("");
  chart.data.datasets[0].data.push(hp);
  if (chart.data.labels.length > 800) {
    chart.data.labels.shift();
    chart.data.datasets[0].data.shift();
  }
  if (redraw) chart.update("none");

  if (d.event) {
    const li = document.createElement("li");
    li.innerHTML = `<span class="t">${per} ${escapeHtml(d.clock || "")}</span>${escapeHtml(d.event)}`;
    eventLog.prepend(li);
    while (eventLog.children.length > 60) eventLog.removeChild(eventLog.lastChild);
  }
}

// ---------------------------------------------------------------- streams
function openSocket(path) {
  if (ws) { ws.onclose = null; ws.close(); }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}${path}`);
  ws.onclose = () => {
    startBtn.disabled = false;
    if (statusPill.textContent === "live") setStatus("disconnected");
  };
  return ws;
}

function startLive(game) {
  let home = game.home, away = game.away;
  resetUI(home, away);
  setStatus("connecting…");
  const sock = openSocket(`/ws/nba/${game.game_id}`);

  sock.onmessage = (msg) => {
    const d = JSON.parse(msg.data);
    switch (d.type) {
      case "meta":
        home = d.home; away = d.away;
        homeLabel.textContent = home; awayLabel.textContent = away;
        setStatus(d.status === 1 ? "pregame" : d.status === 3 ? "final" : "live",
                  d.status === 1 ? "pregame" : d.status === 2 ? "live" : null);
        break;
      case "pregame":
        setStatus("pregame", "pregame");
        clockEl.textContent = d.status_text || "Waiting for tip-off";
        break;
      case "history":
      case "event":
        d.events.forEach(ev => applyEvent(ev, home, away, false));
        chart.update("none");
        if (statusPill.textContent !== "final") setStatus("live", "live");
        break;
      case "warning":
        console.warn(d.message);
        break;
      case "final":
        setStatus("final");
        scorelineEl.textContent = `${away} ${d.away_score} – ${d.home_score} ${home} · Final`;
        startBtn.disabled = false;
        break;
    }
  };
}

function startReplay(game) {
  resetUI(game.home, game.away);
  setStatus("live", "live");
  const sock = openSocket(`/ws/live/${game.game_id}`);
  sock.onmessage = (msg) => {
    const d = JSON.parse(msg.data);
    if (d.error) { setStatus("error"); return; }
    applyEvent(d, game.home, game.away);
    if (d.final) { setStatus("final"); startBtn.disabled = false; }
  };
}

startBtn.addEventListener("click", () => {
  const { kind, game } = selectedGame();
  if (!game) return;
  startBtn.disabled = kind === "demo";  // a live game can be re-opened any time
  if (kind === "live") startLive(game); else startReplay(game);
});

gameSelect.addEventListener("change", onSelectionChange);

(async function init() {
  initChart();
  loadModelInfo();
  await loadGames();
  setInterval(loadGames, 60_000);  // keep today's slate and scores fresh
})();
