"""旅行常用句测试集 (data/eval/travel100.jsonl, 100 句 × 10 个场景) 上的端到端评估。

  mt       翻译：opus-mt-zh-en，beam=4（本地版）和 greedy（≈ 在线版）对参考译文的 chrF；
           回译和原中文的字符 chrF，能不能用来发现翻错的句子
  translit 谐音：用参考英文转写，Tingting 中文语音念谐音，再用 App 的打分器（强制对齐 + GOP + 校准）打分
           - 每个词分别对"字典读音"和"句中弱读"打分，取较高的（对弱读和不弱读的系统都公平）
           - 也试过自由音素识别的 PER：识别器听到中文就输出普通话音素符号 (kh, ʐ, ɑu)，所有系统 PER 都≈0.9，没有区分度
           - 试过用英语语音识别 Whisper small.en 当"听者"：中文 TTS 念的谐音它基本听不懂（Thank you → "Seung-koo-yo"），
             所有系统的 WER 都接近 100%，分不出差别，所以没有用
           系统：old（旧版：数字被丢掉）/ word（+数字规范化）/ weak（+虚词弱读）/ full（+连读）/ english（英语语音念原句，上限）
运行：.venv/bin/python eval/travel_eval.py mt|translit
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
OUT = ROOT / "eval" / "results"
DATA = [json.loads(l) for l in open(ROOT / "data/eval/travel100.jsonl", encoding="utf-8")]
SYSTEMS = {"old": (), "word": ("norm",), "weak": ("norm", "weak"), "full": ("norm", "weak", "link")}


def boot(v, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(v, float)
    return 1.96 * np.std([rng.choice(v, len(v)).mean() for _ in range(n)])


# ---------------- 翻译 ----------------
def run_mt():
    import sacrebleu
    import torch
    import translate as T

    eng = T.ENGINES["en"]
    tok, model = T._load(eng[0][0], eng[0][1]) if isinstance(eng[0], tuple) else T._load(*eng[:2])

    def gen(texts, beams):
        with torch.inference_mode():
            b = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
            o = model.generate(**b, num_beams=beams, max_length=160)
        return [s.strip() for s in tok.batch_decode(o, skip_special_tokens=True)]

    zh = [d["zh"] for d in DATA]
    ref = [d["en"] for d in DATA]
    rows = []
    beam = [x for i in range(0, 100, 20) for x in gen(zh[i:i + 20], 4)]
    greedy = [x for i in range(0, 100, 20) for x in gen(zh[i:i + 20], 1)]
    back = T.translate(beam, "en", back=True)
    for d, b, g, bk in zip(DATA, beam, greedy, back):
        rows.append({**d, "beam": b, "greedy": g, "back": bk,
                     "chrf_beam": sacrebleu.sentence_chrf(b, [d["en"]]).score,
                     "chrf_greedy": sacrebleu.sentence_chrf(g, [d["en"]]).score,
                     "chrf_back": sacrebleu.sentence_chrf(" ".join(bk), [" ".join(d["zh"])]).score})
    (OUT / "travel_mt.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    cb = np.array([r["chrf_beam"] for r in rows]); cg = np.array([r["chrf_greedy"] for r in rows])
    ck = np.array([r["chrf_back"] for r in rows])
    lines = ["Travel-100 · zh→en MT (opus-mt-zh-en)",
             f"corpus chrF  beam4 {sacrebleu.corpus_chrf(beam, [ref]).score:.1f} · greedy {sacrebleu.corpus_chrf(greedy, [ref]).score:.1f}",
             f"sentence chrF mean  beam4 {cb.mean():.1f} ± {boot(cb):.1f} · greedy {cg.mean():.1f} ± {boot(cg):.1f}",
             f"back-translation chrF (zh) mean {ck.mean():.1f}; Spearman with forward chrF "
             f"{__import__('scipy.stats', fromlist=['x']).spearmanr(ck, cb)[0]:.2f}",
             "\nlowest forward chrF (beam) — for manual error categorisation:"]
    for r in sorted(rows, key=lambda r: r["chrf_beam"])[:25]:
        lines.append(f"  {r['chrf_beam']:5.1f}  {r['zh']}  →  {r['beam']}   [ref: {r['en']}]   back: {r['back']} ({r['chrf_back']:.0f})")
    (OUT / "travel_mt.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------- 谐音 ----------------
def norm_words(text: str) -> list[str]:
    import sentence
    return [w.strip(".").replace("-", "") for t in sentence.tokenize(text) for w in t["words"]]


def wer(ref: list[str], hyp: list[str]) -> float:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[len(hyp)] / max(1, len(ref))


def lenient_score(sc_c: dict, sc_w: dict) -> tuple[float, float]:
    """每个词取"对字典读音"和"对弱读"两次打分里较高的那个，再按音素数加权平均 → (宽松分, 只对字典读音的分)。"""
    tot, n, tot_c = 0.0, 0, 0.0
    for wc, ww in zip(sc_c["words"], sc_w["words"]):
        pc = [p["score"] for p in wc["phones"] if p["score"] is not None]
        pw = [p["score"] for p in ww["phones"] if p["score"] is not None]
        best = max(np.mean(pc) if pc else 0, np.mean(pw) if pw else 0)
        tot += best * len(pc); tot_c += (np.mean(pc) if pc else 0) * len(pc); n += len(pc)
    return tot / max(1, n), tot_c / max(1, n)


def run_translit():
    import english
    import scoring

    rows = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for k, d in enumerate(DATA):
            en = d["en"]
            cit = english.analyze(en, features=("norm",))          # 字典读音（打分目标）
            weak = english.analyze(en, features=("norm", "weak"))  # 句中弱读
            row = {"en": en, "scene": d["scene"]}
            reads = {name: ("Tingting", " ".join("".join(s["hanzi"] for s in w["syllables"])
                                                for w in english.analyze(en, features=f)))
                     for name, f in SYSTEMS.items()}
            reads["english"] = ("Samantha", en)
            cache = {}
            for name, (voice, txt) in reads.items():
                if (voice, txt) not in cache:
                    f = tmp / f"{len(cache)}.aiff"
                    subprocess.run(["say", "-v", voice, "-o", str(f), txt], check=True)
                    raw = f.read_bytes()
                    sc_c, sc_w = scoring.score(raw, cit), scoring.score(raw, weak)
                    sl, scit = lenient_score(sc_c, sc_w)
                    cache[(voice, txt)] = {"score": sl, "score_citation": scit,
                                           "flagged": np.mean([p.get("flag", False) for w in sc_c["words"] for p in w["phones"]]).item()}
                row[name] = {"read": txt, **cache[(voice, txt)]}
            rows.append(row)
            if (k + 1) % 10 == 0:
                print(f"  {k + 1}/100", flush=True)
    (OUT / "travel_translit.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    report(rows)


def report(rows):
    lines = ["Travel-100 · sound-alike readability (Tingting reads the hanzi → app scorer, forced alignment + GOP)",
             "score = per word, the better of (vs dictionary pronunciation, vs in-sentence weak form); higher = closer to English.",
             "Tried first: Whisper small.en as listener (WER ≈ 100% for every system: 'Thank you' read as 桑克佑 → 'Seung-koo-yo');",
             "free phone recognition PER (≈ 0.9 for every system: recognizer outputs Mandarin phone symbols). Neither discriminates."]
    for name in list(SYSTEMS) + ["english"]:
        w = np.array([r[name]["score"] for r in rows]); c = np.array([r[name]["score_citation"] for r in rows])
        lines.append(f"  {name:8s} score {w.mean():.1f} ± {boot(w):.1f}   (vs dictionary only {c.mean():.1f})")
    rng = np.random.default_rng(0)
    for a, b in (("old", "word"), ("word", "weak"), ("weak", "full"), ("word", "full")):
        diff = np.array([r[b]["score"] - r[a]["score"] for r in rows])
        bs = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
        lines.append(f"  Δ {b} − {a}: {diff.mean():+.2f}  95% CI [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]"
                     f"  better {np.sum(diff > 0)} / worse {np.sum(diff < 0)} / same {np.sum(diff == 0)}")
    lines.append("\nper scene (word → full):")
    for sc in dict.fromkeys(r["scene"] for r in rows):
        rs = [r for r in rows if r["scene"] == sc]
        lines.append(f"  {sc}  {np.mean([r['word']['score'] for r in rs]):.1f} → {np.mean([r['full']['score'] for r in rs]):.1f}")
    lines.append("\nexamples (word → full):")
    for r in rows[:100:7]:
        lines.append(f"  {r['en']}\n    word: {r['word']['read']}  ({r['word']['score']:.0f})"
                     f"\n    full: {r['full']['read']}  ({r['full']['score']:.0f})")
    (OUT / "travel_translit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    {"mt": run_mt, "translit": run_translit,
     "report": lambda: report([json.loads(l) for l in open(OUT / "travel_translit.jsonl", encoding="utf-8")])}[sys.argv[1]]()
