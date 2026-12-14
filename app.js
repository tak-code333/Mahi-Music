/* MAHI MUSIC: static app, no backend. Learning lives in this browser's localStorage. */
const MOODS = [
  { id: "happy", e: "😊", n: "Happy", d: "Cheerful, feel-good" },
  { id: "romantic", e: "❤️", n: "Romantic", d: "Love songs, soft melodies" },
  { id: "sad", e: "🌧️", n: "Sad", d: "Emotional music" },
  { id: "energetic", e: "⚡", n: "Energetic", d: "Upbeat and lively" },
  { id: "calm", e: "🌙", n: "Calm", d: "Peaceful and relaxing" },
  { id: "missing", e: "💌", n: "Missing Taksh", d: "Soft, nostalgic, longing" }
];
const K = "mahiMusic.v1";
const $ = id => document.getElementById(id);
const audio = $("audio");
let songs = [], view = [], mood = null, cur = -1, shuffle = false, model = null;
let st = { liked: {}, bias: {}, log: [], w: null, plays: 0 };

try { st = Object.assign(st, JSON.parse(localStorage.getItem(K) || "{}")); } catch (e) {}
const save = () => { try { localStorage.setItem(K, JSON.stringify(st)); } catch (e) {} };

/* ---------- on-device model (TensorFlow.js) ----------
   A single sigmoid neuron over 36 features: (song mood vector) x (selected mood).
   It learns, per mood, which song qualities Mahi actually likes. */
const feat = (s, m) => {
  const f = new Array(36).fill(0), mi = MOODS.findIndex(x => x.id === m);
  if (mi >= 0) s.v.forEach((x, k) => (f[mi * 6 + k] = x));
  return f;
};
function initModel() {
  if (typeof tf === "undefined") return;
  model = tf.sequential({ layers: [tf.layers.dense({ units: 1, inputShape: [36], activation: "sigmoid", kernelInitializer: "zeros" })] });
  model.compile({ optimizer: tf.train.adam(0.1), loss: "binaryCrossentropy" });
  if (st.w) { try { model.setWeights(st.w.map(a => tf.tensor(a.data, a.shape))); } catch (e) {} }
}
async function learn() {
  if (!model || !st.log.length) return;
  const b = st.log.slice(-60), s = id => songs.find(x => x.id === id);
  const xs = tf.tensor2d(b.map(l => feat(s(l.id), l.m))), ys = tf.tensor2d(b.map(l => [l.y]));
  await model.fit(xs, ys, { epochs: 8, verbose: 0 });
  xs.dispose(); ys.dispose();
  st.w = model.getWeights().map(t => ({ data: Array.from(t.dataSync()), shape: t.shape }));
  save();
}
function prob(s) {
  if (!model || !mood) return 0.5;
  return tf.tidy(() => model.predict(tf.tensor2d([feat(s, mood)])).dataSync()[0]);
}
function score(s) {
  const mi = MOODS.findIndex(x => x.id === mood);
  if (mi < 0) return 0;
  const b = Math.max(-1, Math.min(1, st.bias[s.id] || 0));
  return 0.6 * s.v[mi] + 0.25 * prob(s) + 0.15 * (b + 1) / 2 + (st.liked[s.id] ? 0.05 : 0);
}
function feedback(s, y) {
  if (!s) return;
  st.log.push({ id: s.id, m: mood, y });
  st.log = st.log.slice(-200);
  st.bias[s.id] = Math.max(-1, Math.min(1, (st.bias[s.id] || 0) + (y ? 0.25 : -0.3)));
  save(); learn().then(() => render(false));
}

/* ---------- UI ---------- */
function buildMoods() {
  $("moods").innerHTML = MOODS.map(m => `<button class="mood" data-m="${m.id}" aria-pressed="false"><span class="e">${m.e}</span>${m.n}<small>${m.d}</small></button>`).join("");
  $("moods").onclick = e => {
    const b = e.target.closest(".mood"); if (!b) return;
    mood = mood === b.dataset.m ? null : b.dataset.m;
    document.body.dataset.mood = mood || "";
    document.querySelectorAll(".mood").forEach(x => x.setAttribute("aria-pressed", x.dataset.m === mood));
    render(true);
  };
}
function render(reset) {
  const q = $("search").value.trim().toLowerCase(), sort = $("sort").value;
  let l = songs.filter(s => s.title.toLowerCase().includes(q) || s.artist.toLowerCase().includes(q));
  const sc = new Map(l.map(s => [s.id, score(s)]));
  if (sort === "az") l.sort((a, b) => a.title.localeCompare(b.title));
  else if (sort === "liked") l.sort((a, b) => (st.liked[b.id] ? 1 : 0) - (st.liked[a.id] ? 1 : 0) || sc.get(b.id) - sc.get(a.id));
  else if (mood) l.sort((a, b) => sc.get(b.id) - sc.get(a.id));
  view = l;
  const M = MOODS.find(x => x.id === mood);
  $("listTitle").textContent = M ? `${M.e} ${M.n} picks for Mahi` : "All songs";
  $("learnInfo").textContent = mood
    ? `Ranked by mood and what you've liked or skipped. ${st.log.length} reactions learned so far${model ? " (TensorFlow.js)" : ""}.`
    : "Pick a mood to get recommendations.";
  const playing = cur >= 0 ? songs[cur].id : null, max = Math.max(...sc.values(), 0.01);
  $("list").innerHTML = l.map((s, i) => `<li class="song${s.id === playing ? " on" : ""}" data-i="${i}">
    <img src="${enc(s.art)}" alt="" loading="lazy"><div class="info"><span class="name">${esc(s.title)}</span><small>${esc(s.artist)}</small></div>
    ${mood ? `<span class="match">${Math.round(100 * sc.get(s.id) / max)}%</span>` : ""}
    <button class="heart" data-h="${s.id}" aria-label="Like">${st.liked[s.id] ? "♥" : "♡"}</button></li>`).join("") || "<li>No songs found.</li>";
  if (reset && mood && l.length && !audio.src) setPlayerInfo(l[0], false);
}
const esc = t => t.replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const enc = f => encodeURI(f);
const fmt = t => (isFinite(t) ? Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0") : "0:00");

function setPlayerInfo(s) {
  $("title").textContent = s.title; $("sub").textContent = s.artist; $("cover").src = enc(s.art);
  $("like").textContent = st.liked[s.id] ? "♥" : "♡"; $("like").setAttribute("aria-pressed", !!st.liked[s.id]);
}
function play(s) {
  cur = songs.indexOf(s);
  audio.src = s.url; audio.play().catch(() => {});
  setPlayerInfo(s); st.plays++; save(); render(false);
}
function step(dir, skipped) {
  if (!view.length) return;
  const s = cur >= 0 ? songs[cur] : null;
  if (skipped && s && mood && audio.currentTime < 20) feedback(s, 0);
  let i = view.findIndex(x => x === s);
  i = shuffle ? Math.floor(Math.random() * view.length) : (i + dir + view.length) % view.length;
  play(view[i]);
}
function toggleLike(s) {
  st.liked[s.id] = !st.liked[s.id];
  if (mood) feedback(s, st.liked[s.id] ? 1 : 0); else save();
  if (cur >= 0 && songs[cur] === s) setPlayerInfo(s);
  render(false);
}

/* ---------- events ---------- */
$("list").onclick = e => {
  const h = e.target.closest(".heart"), li = e.target.closest(".song");
  if (h) return toggleLike(songs.find(x => x.id === h.dataset.h));
  if (li) play(view[+li.dataset.i]);
};
$("play").onclick = () => { if (cur < 0) return step(1); audio.paused ? audio.play() : audio.pause(); };
$("next").onclick = () => step(1, true);
$("prev").onclick = () => (audio.currentTime > 4 ? (audio.currentTime = 0) : step(-1));
$("shuffle").onclick = () => { shuffle = !shuffle; $("shuffle").setAttribute("aria-pressed", shuffle); };
$("like").onclick = () => cur >= 0 && toggleLike(songs[cur]);
$("vol").oninput = e => (audio.volume = e.target.value);
$("progress").oninput = e => (audio.currentTime = (e.target.value / 100) * audio.duration || 0);
$("search").oninput = () => render(false);
$("sort").onchange = () => render(false);
audio.onplay = () => ($("play").textContent = "⏸");
audio.onpause = () => ($("play").textContent = "▶");
audio.ontimeupdate = () => { $("cur").textContent = fmt(audio.currentTime); $("progress").value = audio.duration ? (audio.currentTime / audio.duration) * 100 : 0; };
audio.onloadedmetadata = () => ($("dur").textContent = fmt(audio.duration));
audio.onended = () => { if (mood && cur >= 0) feedback(songs[cur], 1); step(1, false); };
audio.onerror = () => ($("sub").textContent = "Couldn't load this file. Check its link in songs.json.");
document.addEventListener("keydown", e => { if (e.code === "Space" && !/INPUT|SELECT/.test(e.target.tagName)) { e.preventDefault(); $("play").click(); } });

/* ---------- start ---------- */
(async function () {
  buildMoods(); initModel(); audio.volume = 0.8;
  const h = new Date().getHours();
  $("welcome").textContent = `${h < 12 ? "Good morning" : h < 18 ? "Good afternoon" : "Good evening"}, Mahi. How are you feeling?`;
  try { songs = await (await fetch("songs.json")).json(); }
  catch (e) { $("list").innerHTML = "<li>Couldn't load songs.json. Open the site through GitHub Pages or a local server (see README).</li>"; return; }
  render(false);
})();
