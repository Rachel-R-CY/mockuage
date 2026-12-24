const $ = (s) => document.querySelector(s);
// 后端接口：本地版调用 FastAPI；GitHub Pages 在线版由 static-api.js 预先设置 window.MOCKUAGE_API（浏览器内计算）
const API = window.MOCKUAGE_API || {
  phrasebook: () => fetch("/api/phrasebook").then((r) => r.json()),
  transliterate: async (body) => {
    const r = await fetch("/api/transliterate", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    return { ok: r.ok, data: await r.json() };
  },
  score: async (fd) => {
    const r = await fetch("/api/score", { method: "POST", body: fd });
    return { ok: r.ok, data: await r.json() };
  },
};
const state = { lang: "en", src: "zh", data: null, phrasebook: [] };
const PLACEHOLDER = { zh: "输入你想说的中文，比如：附近有便宜的餐厅吗？", target: "输入英语 / 日语原文" };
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
    if (state.src === "target") {  // 中文输入时保留原句，只换目标语言
      const p = state.phrasebook[$("#phrase").value];
      $("#text").value = p ? p[state.lang] : state.lang === "en" ? "Thank you" : "ありがとう";
    }
    run();
  })
);

// 输入方式：中文（默认，先翻译）/ 直接输外语
function setSrc(src) {
  state.src = src;
  document.querySelectorAll("#src-seg button").forEach((x) => x.classList.toggle("on", x.dataset.src === src));
  $("#text").placeholder = PLACEHOLDER[src];
}
document.querySelectorAll("#src-seg button").forEach((b) =>
  b.addEventListener("click", () => {
    if (b.dataset.src === state.src) return;
    // 切换时把当前句子换成另一种语言的版本，方便对照
    const d = state.data;
    if (d && d.text) $("#text").value = b.dataset.src === "target" ? d.text : d.translated_from || "";
    setSrc(b.dataset.src);
    $("#text").focus();
  })
);

API.phrasebook().then((list) => {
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
  if (p) { setSrc("zh"); $("#text").value = p.zh; run(); }
});
$("#go").addEventListener("click", run);
$("#text").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); run(); } });

async function run() {
  const text = $("#text").value.trim();
  if (!text) return;
  $("#status").textContent = state.src === "zh"
    ? (state.lang === "ja" ? "翻译中…（第一次用日语翻译要加载模型，约 10–20 秒）" : "翻译中…") : "转写中…";
  const { ok, data } = await API.transliterate({ text, lang: state.lang, src: state.src });
  if (!ok) { $("#status").textContent = "⚠️ " + data.detail; return; }
  $("#status").textContent = data.unknown && data.unknown.length
    ? `词典里没有：${data.unknown.join(", ")}，已跳过` : "";
  state.data = data;
  renderResult(data);
  $("#score").classList.add("hidden");
}

// ---------- 提示程度：汉字谐音 → 只看拼音 → 只看原文（拐杖逐步撤掉）----------
const LEVEL_HINT = {
  hanzi: "字的声调按英语重音选：重读用第四/一声，弱读用低一点的声调",
  pinyin: "不看汉字，照拼音念，声调提示哪里该重读",
  text: "只看原文和音标；忘了就点上面的按钮再看一眼",
};
function setLevel(level) {
  state.level = level;
  localStorage.setItem("mockuage-level", level);
  document.querySelectorAll("#level-seg button").forEach((x) => x.classList.toggle("on", x.dataset.level === level));
  $("#sentence").className = "sentence level-" + level;
  const jaHint = { hanzi: "日语音高起伏小，字优先用平稳的第一声", pinyin: "不看汉字，照拼音念；日语每个音节一样长、一样轻" };
  $("#level-hint").textContent = (state.lang === "ja" && jaHint[level]) || LEVEL_HINT[level];
}
document.querySelectorAll("#level-seg button").forEach((b) => b.addEventListener("click", () => setLevel(b.dataset.level)));

// ---------- 功能 1 + 2：谐音 + 危险音 ----------
function renderResult(d) {
  $("#result-card").classList.remove("hidden");
  $("#practice-card").classList.remove("hidden");
  const from = $("#from");
  const t = d.translation;
  if (t) {
    from.innerHTML = "";
    const main = document.createElement("div");
    main.textContent = `中文「${t.source}」→ ${t.text}`;
    from.append(main);
    const note = document.createElement("div");
    note.className = "back";
    if (t.engine === "phrasebook") note.textContent = "✓ 常用句，翻译经过人工核对";
    else note.textContent = `回译：「${t.back}」 · 机器翻译 (${t.engine})，请看回译确认意思没变`
      + (d.lang === "ja" ? "。日语翻译是实验性的，质量较弱，重要的话（如过敏）请换种说法再试" : "");
    from.append(note);
    from.classList.remove("hidden");
  } else from.classList.add("hidden");

  const sent = $("#sentence");
  sent.innerHTML = "";
  d.words.forEach((w) => {
    const el = document.createElement("div");
    el.className = "word" + (w.weak ? " weak" : "");
    if (w.weak) el.title = "虚词在句子里要弱读：轻、短、带过去（to 念 tə，不是 tuː）";
    const sy = document.createElement("div");
    sy.className = "sylls";
    w.syllables.forEach((s) => {
      const c = document.createElement("div");
      c.className = "syl" + (s.light ? " light" : "") + (s.danger.length ? " danger" : "") + (s.linked ? " linked" : "");
      c.innerHTML = `<span class="hz">${s.hanzi}</span><span class="py">${s.pinyin_mark || s.pinyin || ""}</span>`;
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
  setLevel(state.level || localStorage.getItem("mockuage-level") || "hanzi");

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
  const { ok, data: res } = await API.score(fd);
  if (!ok) { $("#rec-status").textContent = "⚠️ " + res.detail; return; }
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
