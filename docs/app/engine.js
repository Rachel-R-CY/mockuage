/* Mockuage 英语转写引擎（浏览器 / Node 通用）。
 * 逐行移植自 backend/english.py + backend/tones.py；规则表和字表全部来自 data/en.json
 * （由 tools/build_web.py 从 Python 导出），这里只实现算法。
 * 和 Python 版的一致性由 tools/parity_test.py 检查。
 * 句子级处理（数字规范化、虚词弱读、连读）移植自 backend/sentence.py。
 * 不包括：学到的先验（App 默认也不用）、g2p_en 的神经网络生词读音（在线版查不到的词会提示）。
 */
(function (root) {
  let R = null; // 规则表
  let CMU = null; // 词 → "AA1 B ..."
  let VOWELS, APICAL, PALATAL, FRONT_END, BACK_END;

  function init(rules, cmudict) {
    R = rules;
    CMU = cmudict;
    VOWELS = new Set(R.VOWELS);
    APICAL = new Set(R.APICAL);
    PALATAL = new Set(R.PALATAL);
    FRONT_END = new Set(R.FRONT_END);
    BACK_END = new Set(R.BACK_END);
  }

  // Python 的 min() 比较 (cost, pinyin) 元组：先比代价，再按字符串比拼音
  function lt(a, b) {
    return a[0] < b[0] || (a[0] === b[0] && a[1] < b[1]);
  }
  function minTuple(list) {
    let best = list[0];
    for (let k = 1; k < list.length; k++) if (lt(list[k], best)) best = list[k];
    return best;
  }

  function spell(initial, final) {
    let extra = 0.0;
    if (initial === "w") {
      const table = { a: "wa", ai: "wai", an: "wan", ang: "wang", ei: "wei", en: "wen", eng: "weng", uo: "wo",
        o: "wo", u: "wu", i: "wei", e: "wo", ou: "wo" };
      if (!(final in table)) return null;
      extra = ["i", "e", "ou"].includes(final) ? 0.3 : 0.0;
      return [table[final], extra];
    }
    if (initial === "y") {
      const table = { a: "ya", an: "yan", ang: "yang", ao: "yao", e: "ye", ai: "ye", ei: "ye", i: "yi", in: "yin",
        ing: "ying", ong: "yong", ou: "you", u: "you", un: "yun", uo: "yo" };
      if (!(final in table)) return null;
      return [table[final], 0.0];
    }
    if (initial === "") {
      const table = { i: "yi", in: "yin", ing: "ying", u: "wu", uo: "wo", un: "wen", ong: "weng", ui: "wei" };
      return [final in table ? table[final] : final, 0.0];
    }
    if (PALATAL.has(initial)) {
      if (final === "u") extra += 1.0;
      const m = { a: "ia", an: "ian", ang: "iang", ao: "iao", e: "ie", ou: "iu", ong: "iong" };
      if (final in m) {
        final = m[final];
        extra += 0.3;
      }
      if (["ai", "ei", "en", "eng", "uo", "un", "ui", "er", "o"].includes(final)) return null;
    }
    if (APICAL.has(initial) && ["i", "in", "ing"].includes(final)) {
      if (final === "i") extra += 1.2;
      else return null;
    }
    if (final === "o" && !["b", "p", "m", "f"].includes(initial)) final = "uo";
    if (final === "uo" && ["b", "p", "m", "f"].includes(initial)) final = "o";
    if (final === "er") return null;
    if (initial === "r" && final === "i") return ["rui", 0.1];
    if (final === "i" && initial === "f") return ["fei", 0.3];
    return [initial + final, extra];
  }

  function syllableOptions(onset, vowel, stress, coda, prev) {
    let onsets = [["", 0.0]];
    if (onset) {
      onsets = R.ONSET[onset].map((x) => x.slice());
      if (prev === "S" && onset in R.DEASPIRATE) onsets = [[R.DEASPIRATE[onset], 0.0]];
    }
    const key = vowel === "AH" && stress === "0" ? vowel + "0" : vowel;
    const nuclei = R.NUCLEUS[key];
    const out = [];
    for (const [ini, c1] of onsets) {
      for (const [fin0, c2] of nuclei) {
        let fin = fin0;
        let c3 = 0.0;
        if (coda) {
          const [cf, cc] = R.NASAL_CODA[coda];
          const k = fin + "|" + cf;
          if (!(k in R.FINAL_CODA)) continue;
          fin = R.FINAL_CODA[k];
          c3 = cc;
        }
        const sp = spell(ini, fin);
        if (!sp) continue;
        const [py, c4] = sp;
        if (py in R.HANZI) out.push([c1 + c2 + c3 + c4, py]);
      }
    }
    return out;
  }

  // ---------- 声调选字（tones.py）----------
  const MARKS = { a: "āáǎà", o: "ōóǒò", e: "ēéěè", i: "īíǐì", u: "ūúǔù", v: "ǖǘǚǜ" };
  function toneOf(py, ch) {
    for (const c of R.TONES.CANDIDATES[py] || []) if (c[0] === ch) return c[1];
    return 0;
  }
  function pick(py, def, role) {
    const T = R.TONES;
    if (!T.ENABLED || role === "light" || !(role in T.PREF)) return [def, toneOf(py, def)];
    const pref = T.PREF[role];
    let best = null;
    for (const [ch, tone, translit, n] of T.CANDIDATES[py] || []) {
      if (!pref.includes(tone)) continue;
      const fam = ch === def || (translit && n >= 3) ? 0.0 : translit ? T.RARE_TRANSLIT : T.NOT_TRANSLIT;
      const cost = pref.indexOf(tone) * T.TONE_STEP + fam + (ch === def ? 0 : T.NOT_DEFAULT);
      if (best === null || cost < best[0]) best = [cost, ch, tone];
    }
    if (best === null) return [def, toneOf(py, def)];
    return [best[1], best[2]];
  }
  function mark(py, tone) {
    if (!py || ![1, 2, 3, 4].includes(tone)) return py.replace(/v/g, "ü");
    let i = -1;
    for (const v of "aoe") if (py.includes(v)) { i = py.indexOf(v); break; }
    if (i < 0) i = Math.max(py.lastIndexOf("i"), py.lastIndexOf("u"), py.lastIndexOf("v"));
    return (py.slice(0, i) + MARKS[py[i]][tone - 1] + py.slice(i + 1)).replace(/v/g, "ü");
  }
  function englishRole(stress, light) {
    if (light || stress === null) return "light";
    return { 1: "stressed", 2: "secondary" }[stress] || "unstressed";
  }

  // ---------- DP（transliterate_arpa）----------
  function transliterateArpa(arpa) {
    const phones = arpa.map((p) => [p.replace(/\d/g, ""), (p.match(/\d/) || ["1"])[0]]);
    const n = phones.length;
    const best = new Array(n + 1).fill(Infinity);
    const back = new Array(n + 1).fill(null);
    best[0] = 0.0;
    const isV = phones.map(([p]) => VOWELS.has(p));

    for (let i = 0; i < n; i++) {
      if (best[i] === Infinity) continue;
      const prev = i > 0 ? phones[i - 1][0] : null;
      if (!isV[i]) {
        const base = phones[i][0];
        let cost = 1.0;
        if ((base === "L" || base === "R") && i > 0 && isV[i - 1] && !(i + 1 < n && isV[i + 1])) cost = 0.5;
        const py = R.STANDALONE[base];
        if (best[i] + cost < best[i + 1]) {
          best[i + 1] = best[i] + cost;
          back[i + 1] = [i, py, true];
        }
      }
      for (const onsetLen of [0, 1]) {
        const v = i + onsetLen;
        if (v >= n || !isV[v]) continue;
        if (onsetLen === 1 && isV[i]) continue;
        for (const codaLen of [0, 1]) {
          const end = v + 1 + codaLen;
          if (codaLen) {
            if (end > n || !(phones[v + 1][0] in R.NASAL_CODA)) continue;
            if (end < n && isV[end]) continue;
          }
          let opts = syllableOptions(onsetLen ? phones[i][0] : null, phones[v][0], phones[v][1],
            codaLen ? phones[v + 1][0] : null, prev);
          let glide = [];
          if (onsetLen === 0 && i > 0 && isV[i - 1]) {
            const pv = phones[i - 1][0];
            const g = FRONT_END.has(pv) ? "Y" : BACK_END.has(pv) ? "W" : null;
            if (g) glide = syllableOptions(g, phones[v][0], phones[v][1], codaLen ? phones[v + 1][0] : null, null);
          }
          if (!opts.length && !glide.length) continue;
          if (glide.length) opts = opts.concat(glide.map(([c, py]) => [c - 0.3 + 0.05, py]));
          let [c, py] = minTuple(opts);
          if (onsetLen === 0 && i > 0 && isV[i - 1]) c += 0.3;
          if (best[i] + c < best[end]) {
            best[end] = best[i] + c;
            back[end] = [i, py, false];
          }
        }
      }
    }
    const sylls = [];
    let j = n;
    while (j > 0) {
      const [i, py, light] = back[j];
      sylls.push({ start: i, end: j, pinyin: py, light });
      j = i;
    }
    sylls.reverse();
    for (const s of sylls) {
      const def = s.light ? (R.STANDALONE_HANZI[s.pinyin] || R.HANZI[s.pinyin]) : R.HANZI[s.pinyin];
      let stress = null;
      for (let k = s.start; k < s.end; k++) if (isV[k]) { stress = phones[k][1]; break; }
      [s.hanzi, s.tone] = pick(s.pinyin, def, englishRole(stress, s.light));
      s.pinyin_mark = mark(s.pinyin, s.tone);
    }
    return sylls;
  }

  function phoneDangers(phones, idx) {
    const p = phones[idx][0];
    const afterVowel = idx > 0 && VOWELS.has(phones[idx - 1][0]);
    const beforeVowel = idx + 1 < phones.length && VOWELS.has(phones[idx + 1][0]);
    let d = { TH: "th_voiceless", DH: "th_voiced", V: "v", AE: "ae", IH: "ih", UH: "uh", ER: "er", Z: "z_voiced" }[p] || null;
    if (p === "R") d = beforeVowel ? "r" : afterVowel ? "r_coda" : "r";
    if (p === "L" && !beforeVowel) d = "dark_l";
    return d ? [d] : [];
  }

  function toIpa(base, stress) {
    if (base === "AH" && stress === "0") return "ə";
    if (base === "ER" && stress !== "0") return "ɜː";
    if (base === "IY" && stress === "0") return "i";
    return R.ARPA_IPA[base];
  }

  // 读音：CMUdict；查不到时试着拆成两个词典词（如 sunbath = sun + bath），否则返回 null
  function lookup(word) {
    const w = word.toLowerCase();
    if (w in CMU) return CMU[w].split(" ");
    for (let k = w.length - 2; k >= 2; k--) {
      const a = w.slice(0, k), b = w.slice(k);
      if (a in CMU && b in CMU) return CMU[a].split(" ").concat(CMU[b].split(" "));
    }
    return null;
  }

  // ---------- 句子级处理（sentence.py）：数字规范化、虚词弱读、连读 ----------
  const TOKEN_RE = /[ap]\.m\.?|[A-Za-z]+(?:['\-][A-Za-z]+)*|\d+(?::\d\d)?|[,.!?;:()"]/gi;
  const PUNCT = /^[,.!?;:()"]$/;
  function numberWords(n) {
    const S = R.SENTENCE;
    if (n < 20) return [S.ONES[n]];
    if (n < 100) return [S.TENS[Math.floor(n / 10)]].concat(n % 10 ? [S.ONES[n % 10]] : []);
    if (n < 1000) return [S.ONES[Math.floor(n / 100)], "hundred"].concat(n % 100 ? numberWords(n % 100) : []);
    if (n < 10000) return numberWords(Math.floor(n / 1000)).concat(["thousand"], n % 1000 ? numberWords(n % 1000) : []);
    return String(n).split("").map((d) => S.ONES[+d]);
  }
  function spoken(tok) {
    const t = tok.toLowerCase();
    if (/^[ap]\.m\.?$/.test(t)) return [t.replace(/\.+$/, "") + "."];
    const m = t.match(/^(\d+):(\d\d)$/);
    if (m) {
      const h = +m[1], mm = +m[2];
      return numberWords(h).concat(mm === 0 ? [] : mm < 10 ? ["oh"].concat(numberWords(mm)) : numberWords(mm));
    }
    if (/^\d+$/.test(t)) return numberWords(+t);
    if (t.includes("-") && !(t in R.SENTENCE.OVERRIDES)) return t.split("-");
    return [t];
  }
  function tokenize(text) {
    const out = [];
    let brk = true;
    for (const m of text.matchAll(TOKEN_RE)) {
      const t = m[0];
      if (PUNCT.test(t)) { brk = true; continue; }
      out.push({ text: t, words: spoken(t), brk });
      brk = false;
    }
    return out;
  }
  const base = (p) => p.replace(/\d/g, "");
  function plan(text, link) {
    const S = R.SENTENCE;
    const NO_LINK = new Set(S.NO_LINK);
    const toks = tokenize(text);
    for (const t of toks) {
      let arpa = [];
      for (const w of t.words) {
        const p = w in S.OVERRIDES ? S.OVERRIDES[w].split(" ") : lookup(w);
        if (!p) { arpa = null; break; }
        arpa = arpa.concat(p);
      }
      t.arpa = arpa;
    }
    toks.forEach((t, k) => {
      if (t.arpa === null) return;
      const nxt = k + 1 < toks.length ? toks[k + 1] : null;
      const goesOn = nxt !== null && !nxt.brk && nxt.arpa && nxt.arpa.length > 0;
      const w = t.text.toLowerCase();
      t.weak = false;
      if (w in S.WEAK && goesOn && t.words.length === 1) {
        t.arpa = S.WEAK[w][VOWELS.has(base(nxt.arpa[0])) ? 1 : 0].split(" ");
        t.weak = true;
      }
      t.translit = t.arpa.slice();
      t.borrowed = false;
      t.gave = false;
    });
    for (let k = 1; link && k < toks.length; k++) {
      const a = toks[k - 1], b = toks[k];
      if (b.brk || a.arpa === null || b.arpa === null || a.gave || a.borrowed) continue;
      const last = a.translit.length ? base(a.translit[a.translit.length - 1]) : null;
      if (a.translit.length >= 2 && !VOWELS.has(last) && !NO_LINK.has(last) && VOWELS.has(base(b.translit[0]))) {
        b.translit = [a.translit[a.translit.length - 1]].concat(b.translit);
        a.translit = a.translit.slice(0, -1);
        a.gave = true;
        b.borrowed = true;
      }
    }
    return toks;
  }

  // opts.link：连读（默认关，和本地版一样）
  function analyze(text, opts = {}) {
    const out = [], unknown = [];
    let prevPhone = null;
    for (const t of plan(text, !!opts.link)) {
      if (t.arpa === null) { unknown.push(t.text); continue; }
      const arpa = t.arpa.filter((p) => base(p) in R.ARPA_IPA);
      if (!arpa.length) continue;
      const phones = arpa.map((p) => [base(p), (p.match(/\d/) || ["1"])[0]]);
      const tl = t.translit.filter((p) => base(p) in R.ARPA_IPA);
      const tphones = tl.map(base);
      const sylls = transliterateArpa(tl);
      const phoneList = phones.map(([b, st], k) => ({ ipa: toIpa(b, st), arpa: b, danger: phoneDangers(phones, k) }));
      const off = t.borrowed ? 1 : 0;
      const syllList = sylls.map((s) => {
        const dangers = [], own = [];
        for (let j = s.start; j < s.end; j++) {
          const src = j < off ? prevPhone : phoneList[j - off];
          if (j >= off) own.push(j - off);
          for (const d of src ? src.danger : []) if (!dangers.includes(d)) dangers.push(d);
        }
        if (s.light && !["N", "NG", "M", "L", "R"].includes(tphones[s.start])) dangers.push("cluster");
        return { hanzi: s.hanzi, pinyin: s.pinyin, pinyin_mark: s.pinyin_mark, tone: s.tone, light: s.light,
          linked: s.start < off, phones: own, danger: dangers };
      });
      out.push({ text: t.text, phones: phoneList, syllables: syllList, weak: t.weak });
      prevPhone = phoneList[phoneList.length - 1];
    }
    return { words: out, unknown };
  }

  const api = { init, analyze, transliterateArpa, lookup };
  root.MockuageEngine = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
