const $ = (s) => document.querySelector(s);
const state = { lang: "en", data: null, phrasebook: [] };
const TTS_LANG = { en: "en-US", ja: "ja-JP" };

// ---------- TTS (Web Speech API) ----------
function pickVoice(lang) {
  const vs = speechSynthesis.getVoices().filter((v) => v.lang.replace("_", "-").startsWith(lang.slice(0, 2)));
  const pref = { en: ["Samantha", "Alex", "Google US English"], ja: ["Kyoko", "Otoya", "Google 日本語"] }[lang.slice(0, 2)] || [];
  return vs.find((v) => pref.some((p) => v.name.includes(p))) || vs[0];
}
function speak(text, lang, rate = 1) {
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = TTS_LANG[lang] || lang;
  u.rate = rate;
  const v = pickVoice(u.lang);
  if (v) u.voice = v;
  speechSynthesis.speak(u);
}
speechSynthesis.onvoiceschanged = () => {};

// ---------- 输入 ----------
document.querySelectorAll("#lang-seg button").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll("#lang-seg button").forEach((x) => x.classList.remove("on"));
    b.classList.add("on");
    state.lang = b.dataset.lang;
    const p = state.phrasebook[$("#phrase").value];
    if (p) $("#text").value = p[state.lang];
    else $("#text").value = state.lang === "en" ? "Thank you" : "ありがとう";
    run();
  })
);

fetch("/api/phrasebook").then((r) => r.json()).then((list) => {
  state.phrasebook = list;
  const groups = {};
  list.forEach((p, i) => (groups[p.scene] ||= []).push([p, i]));
  for (const [scene, items] of Object.entries(groups)) {
    const og = document.createElement("optgroup");
    og.label = scene;
    items.forEach(([p, i]) => og.append(new Option(p.zh, i)));
    $("#phrase").append(og);
  }
});
$("#phrase").addEventListener("change", () => {
  const p = state.phrasebook[$("#phrase").value];
  if (p) { $("#text").value = p.zh; run(); }
});
$("#go").addEventListener("click", run);
$("#text").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); run(); } });

async function run() {
  const text = $("#text").value.trim();
  if (!text) return;
  $("#status").textContent = "转写中…";
  const r = await fetch("/api/transliterate", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, lang: state.lang }),
  });
  const data = await r.json();
  if (!r.ok) { $("#status").textContent = "⚠️ " + data.detail; return; }
  $("#status").textContent = "";
  state.data = data;
  renderResult(data);
  $("#score").classList.add("hidden");
}

// ---------- 功能 1 + 2：谐音 + 危险音 ----------
function renderResult(d) {
  $("#result-card").classList.remove("hidden");
  $("#practice-card").classList.remove("hidden");
  const from = $("#from");
  if (d.translated_from) { from.textContent = `中文「${d.translated_from}」→ ${d.text}`; from.classList.remove("hidden"); }
  else from.classList.add("hidden");

  const sent = $("#sentence");
  sent.innerHTML = "";
  d.words.forEach((w) => {
    const el = document.createElement("div");
    el.className = "word";
    const sy = document.createElement("div");
    sy.className = "sylls";
    w.syllables.forEach((s) => {
      const c = document.createElement("div");
      c.className = "syl" + (s.light ? " light" : "") + (s.danger.length ? " danger" : "");
      c.innerHTML = `<span class="hz">${s.hanzi}</span><span class="py">${s.pinyin || ""}</span>`;
      if (s.danger.length) {
        c.title = s.danger.map((x) => d.dangers[x].title).join("\n");
        c.addEventListener("click", () => focusDanger(s.danger[0]));
      }
      sy.append(c);
    });
    el.append(sy);
    el.insertAdjacentHTML("beforeend",
      `<span class="orig">${w.text}</span>` +
      (w.reading && w.reading !== w.text ? `<span class="ipa">${w.reading}</span>` : "") +
      `<span class="ipa">/${w.phones.map((p) => p.ipa).join("")}/</span>`);
    sent.append(el);
  });

  const box = $("#dangers");
  box.innerHTML = "";
  Object.entries(d.dangers).forEach(([id, info]) => {
    const c = document.createElement("div");
    c.className = "dcard";
    c.id = "d-" + id;
    c.innerHTML = `<div class="lab">⚠️ ${info.label}</div><div class="ttl">${info.title}</div>
      <div class="tip">${info.tip}</div><div class="mouth">${info.mouth}</div>
      <div class="pair">对比听：</div>`;
    info.pair.forEach((wd) => {
      const b = document.createElement("button");
      b.textContent = "▶ " + wd;
      b.onclick = () => speak(wd, info.lang, 0.8);
      c.querySelector(".pair").append(b);
    });
    box.append(c);
  });
}
function focusDanger(id) {
  const c = document.getElementById("d-" + id);
  if (!c) return;
  c.scrollIntoView({ behavior: "smooth", block: "nearest" });
  c.classList.add("flash");
  setTimeout(() => c.classList.remove("flash"), 1200);
}
$("#play").onclick = () => state.data && speak(state.data.text, state.lang, 1);
$("#play-slow").onclick = () => state.data && speak(state.data.text, state.lang, 0.6);

// ---------- 功能 4：跟读打分 ----------
let recorder = null, chunks = [];
$("#rec").addEventListener("click", async () => {
  if (recorder && recorder.state === "recording") { recorder.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recorder = new MediaRecorder(stream);
    chunks = [];
    recorder.ondataavailable = (e) => chunks.push(e.data);
    recorder.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      $("#rec").classList.remove("recording");
      $("#rec").textContent = "🎙 开始跟读";
      submitAudio(new Blob(chunks, { type: recorder.mimeType }), "rec.webm");
    };
    recorder.start();
    $("#rec").classList.add("recording");
    $("#rec").textContent = "⏹ 停止并打分";
    $("#rec-status").textContent = "录音中… 读完点停止";
  } catch (e) {
    $("#rec-status").textContent = "⚠️ 无法使用麦克风：" + e.message + "（可改用上传音频）";
  }
});
$("#file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) submitAudio(f, f.name); });

async function submitAudio(blob, name) {
  if (!state.data) return;
  $("#rec-status").textContent = "打分中…（首次需加载模型，约 10 秒）";
  const fd = new FormData();
  fd.append("text", state.data.text);
  fd.append("lang", state.lang);
  fd.append("audio", blob, name);
  const r = await fetch("/api/score", { method: "POST", body: fd });
  const res = await r.json();
  if (!r.ok) { $("#rec-status").textContent = "⚠️ " + res.detail; return; }
  $("#rec-status").textContent = `录音 ${res.duration}s`;
  renderScore(res);
}

const cls = (s) => (s == null ? "" : s >= 80 ? "g" : s >= 60 ? "m" : "b");
// 音素/音节：红色只给被校准模型"提示"的音（flag），避免冤枉；其余按分数分绿/黄
const pcls = (s, flag) => (s == null ? "" : flag ? "b" : s >= 85 ? "g" : "m");
function renderScore(res) {
  $("#score").classList.remove("hidden");
  const ring = $("#ring");
  ring.style.setProperty("--p", res.overall);
  ring.style.setProperty("--c", `var(--${{ g: "good", m: "mid", b: "bad" }[cls(res.overall)]})`);
  $("#overall").textContent = res.overall;

  const sw = $("#score-words");
  sw.innerHTML = "";
  const ph = $("#phones");
  ph.innerHTML = "";
  res.words.forEach((w, wi) => {
    const src = state.data.words[wi];
    const box = document.createElement("span");
    box.className = "sw";
    src.syllables.forEach((s, si) => {
      const sc = w.syllable_scores[si];
      const c = pcls(sc, w.syllable_flags && w.syllable_flags[si]);
      box.insertAdjacentHTML("beforeend",
        `<span class="sc ${c} bg-${c}" title="${sc ?? "-"} 分">${s.hanzi}</span>`);
    });
    sw.append(box);
    w.phones.forEach((p) => {
      ph.insertAdjacentHTML("beforeend",
        `<span class="ph ${pcls(p.score, p.flag)} bg-${pcls(p.score, p.flag)}" title="${p.heard ? "听起来像 " + p.heard : ""}">${p.ipa}${
          p.heard ? "→" + p.heard : ""}<sub>${p.score ?? "-"}</sub></span>`);
    });
  });

  const fb = $("#feedback");
  fb.innerHTML = "";
  if (!res.feedback.length) fb.innerHTML = `<li class="ok">👏 每个音都很到位！可以试试不看谐音直接读。</li>`;
  res.feedback.forEach((f) => {
    fb.insertAdjacentHTML("beforeend",
      `<li><span class="w">${f.word} · ${f.hanzi}</span>${f.message} <span class="hint">(${f.score} 分)</span></li>`);
  });
  $("#exp").textContent = res.expected;
  $("#recog").textContent = res.recognized;
}

run();
