/* GitHub Pages 在线版：在浏览器里实现本地版后端的接口（window.MOCKUAGE_API），app.js 不用改。
 * - 转写 / 危险音 / 声调选字：engine.js + data/en.json + data/cmudict.json
 * - 中文输入：先查人工核对的常用句；查不到再用 transformers.js 在浏览器里跑 opus-mt-zh-en（和本地版同一个模型），
 *   并用 opus-mt-en-zh 回译给用户核对意思。模型第一次用时从 Hugging Face 下载，之后浏览器会缓存。
 * - 跟读打分：模型太大 (1.2 GB) 放不进浏览器，在线版不提供，页面上指向演示视频和本地版。
 */
(function () {
  const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.1";
  const MT = { fwd: "Xenova/opus-mt-zh-en", back: "Xenova/opus-mt-en-zh" };

  const V = new URL(document.currentScript.src).searchParams.get("v") || "";  // 构建版本号，数据文件跟着刷新缓存
  const status = (t) => { const el = document.querySelector("#status"); if (el) el.textContent = t; };

  const ready = (async () => {
    status("加载词典中…（约 4 MB，只有第一次）");
    const [rules, cmu] = await Promise.all(
      ["data/en.json", "data/cmudict.json"].map((u) => fetch(`${u}?v=${V}`).then((r) => r.json())));
    window.MockuageEngine.init(rules, cmu);
    status("");
    return rules;
  })();

  // 两个方向的模型各约 113 MB：先只下正向的，结果先显示；回译模型在后台加载，好了再把回译补到页面上
  const mt = {};
  let pipelineFn = null;
  function loadMT(dir) {
    if (mt[dir]) return mt[dir];
    mt[dir] = (async () => {
      if (!pipelineFn) {
        const tf = await import(TRANSFORMERS);
        tf.env.allowLocalModels = false;
        pipelineFn = tf.pipeline;
      }
      return pipelineFn("translation", MT[dir], {
        dtype: "q8",
        progress_callback: dir === "fwd" ? (p) => {
          if (p.status === "progress" && p.total) progress[p.file] = [p.loaded, p.total];
          const [l, t] = Object.values(progress).reduce((x, [u, v]) => [x[0] + u, x[1] + v], [0, 0]);
          if (t && l < t) status(`第一次使用要下载翻译模型（约 113 MB，之后浏览器会缓存）… ${(l / 1e6).toFixed(0)} / ${(t / 1e6).toFixed(0)} MB`);
        } : undefined,
      });
    })();
    mt[dir].catch(() => { delete mt[dir]; });
    return mt[dir];
  }
  const progress = {};

  async function fillBackTranslation(en) {
    try {
      const back = (await (await loadMT("back"))(en, { max_new_tokens: 160 }))[0].translation_text;
      const note = document.querySelector("#from .back");
      if (note && note.dataset.pending === en) {
        note.textContent = `回译：「${back}」 · 机器翻译 (opus-mt-zh-en · 浏览器内)，请看回译确认意思没变`;
        delete note.dataset.pending;
      }
    } catch (e) {
      const note = document.querySelector("#from .back");
      if (note && note.dataset.pending === en) note.textContent = "（回译模型加载失败，请自己确认翻译的意思）";
    }
  }

  const norm = (s) => s.trim().replace(/[。！？!?，,\s]+$/u, "");
  const hasCJK = (s) => /[一-鿿]/u.test(s) && !/[぀-ヿ]/u.test(s);

  async function transliterate({ text, lang, src }) {
    const rules = await ready;
    text = text.trim();
    if (lang !== "en") return { ok: false, data: { detail: "在线版目前只支持英语；日语请用本地版（见项目主页）" } };
    if (!text) return { ok: false, data: { detail: "请输入文本" } };
    const phrase = rules.PHRASEBOOK.find((p) => norm(p.zh) === norm(text));
    src = src || (hasCJK(text) ? "zh" : "target");
    let translation = null;
    if (src === "zh") {
      if (phrase) translation = { source: phrase.zh, text: phrase.en, back: null, engine: "phrasebook" };
      else {
        if (!hasCJK(text)) return { ok: false, data: { detail: "「我说中文」模式请输入中文；要直接输英语，点「直接输外语」" } };
        try {
          const fwd = await loadMT("fwd");
          status("翻译中…");
          const en = (await fwd(text, { max_new_tokens: 160 }))[0].translation_text;
          translation = { source: text, text: en, back: "…", engine: "opus-mt-zh-en · 浏览器内" };
          setTimeout(() => {
            const note = document.querySelector("#from .back");
            if (note) { note.dataset.pending = en; note.textContent = "回译核对：正在加载回译模型（约 113 MB，只下载一次）…"; }
            fillBackTranslation(en);
          }, 0);
        } catch (e) {
          return { ok: false, data: { detail: "翻译模型加载失败（" + e.message + "），请从常用句里选，或直接输英语" } };
        }
      }
      text = translation.text;
    }
    const { words, unknown } = window.MockuageEngine.analyze(text);
    if (!words.length) {
      return { ok: false, data: { detail: unknown.length ? `词典里没有这些词：${unknown.join(", ")}（在线版只认识词典里的词）` : "没有识别到可转写的英文" } };
    }
    const used = [];
    words.forEach((w) => w.syllables.forEach((s) => s.danger.forEach((d) => { if (!used.includes(d)) used.push(d); })));
    return {
      ok: true,
      data: {
        lang, text, translated_from: translation ? translation.source : null, translation, words, unknown,
        dangers: Object.fromEntries(used.map((d) => [d, rules.DANGERS[d]])),
      },
    };
  }

  window.MOCKUAGE_API = {
    phrasebook: () => ready.then((r) => r.PHRASEBOOK),
    transliterate,
    score: async () => ({ ok: false, data: { detail: "在线版不提供打分（语音模型 1.2 GB，放不进浏览器）" } }),
  };

  // 在线版的界面差异：日语按钮停用；跟读打分卡片换成说明
  const ja = document.querySelector('#lang-seg button[data-lang="ja"]');
  if (ja) { ja.disabled = true; ja.title = "在线版只支持英语，日语请用本地版"; ja.textContent = "日本語（本地版）"; }
  const badge = document.querySelector(".badge");
  if (badge) badge.textContent = "在线版 · 普通话 → English";
  const practice = document.querySelector("#practice-card");
  if (practice) {
    // 不删元素（app.js 还会给它们绑事件），只隐藏，再加一段说明
    practice.querySelectorAll(".row, #score").forEach((el) => (el.style.display = "none"));
    practice.insertAdjacentHTML("beforeend", `<p class="hint">打分要用一个 1.2 GB 的语音模型，放不进网页，所以在线版先只能 <b>▶ 听标准音、跟着念</b>。
      想看打分效果：<a href="../#demo">看演示视频</a>；想自己录音打分：<a href="https://github.com/Rachel-R-CY/mockuage#readme">在电脑上运行本地版</a>。</p>`);
  }
})();
