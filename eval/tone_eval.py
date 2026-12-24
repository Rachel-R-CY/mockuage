"""声调选字评估：按重音选声调，能不能让谐音念出来的"重音位置"更像英语？

做法（往返）：
  谐音汉字 → macOS 中文语音 (Tingting) 念 → App 打分器做强制对齐，得到每个谐音音节的时间段
  → librosa pyin 测每个音节的平均音高（半音）→ 看最高的那个音节是不是英语重读音节
对比：默认用字 / 声调选字 / 英语语音 (Samantha) 念英文原词（参考上限）。
同时记录音素打分（overall），确认换字没有让音素变差。
词表：CMUdict 里的测试集人名 + 常用多音节词，只取 2–4 个元音音节、有唯一主重音的词。
需要：macOS `say`、正在运行的本地服务 (./run.sh)。
运行：.venv/bin/python eval/tone_eval.py [--n 120]
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
import english  # noqa: E402

API = "http://127.0.0.1:8000/api/score"
OUT = ROOT / "eval" / "results"
COMMON = ("coffee banana hotel restaurant beautiful tomorrow computer chocolate hospital museum police "
          "airport ticket station photo moment again hello thank you water problem address passport "
          "breakfast dinner yesterday umbrella pharmacy medicine taxi subway elevator market supermarket "
          "delicious expensive important example family holiday camera telephone").split()


def tts(tmp: Path, voice: str, text: str) -> Path:
    f = tmp / f"{voice}.aiff"
    subprocess.run(["say", "-v", voice, "-o", str(f), text], check=True)
    return f


def score(audio: Path, word: str) -> dict | None:
    r = subprocess.run(["curl", "-s", "-X", "POST", API, "--form-string", f"text={word}",
                        "--form-string", "lang=en", "-F", f"audio=@{audio}"], capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except Exception:
        return None


def syllable_pitch(audio: Path, res: dict, sylls: list[dict]) -> list[float | None]:
    y, sr = librosa.load(str(audio), sr=16000)
    f0, voiced, _ = librosa.pyin(y, fmin=70, fmax=450, sr=sr, frame_length=1024, hop_length=160)
    times = librosa.times_like(f0, sr=sr, hop_length=160)
    phones = res["words"][0]["phones"]
    starts = [phones[s["phones"][0]].get("t") if s["phones"] else None for s in sylls]
    out = []
    for i, s in enumerate(sylls):
        t0 = starts[i]
        t1 = next((x for x in starts[i + 1:] if x is not None), len(y) / sr)
        if t0 is None or s["light"]:
            out.append(None)
            continue
        m = (times >= t0) & (times < t1) & voiced & ~np.isnan(f0)
        out.append(float(np.mean(12 * np.log2(f0[m] / 100))) if m.sum() >= 3 else None)
    return out


def stressed_index(sylls: list[dict], phones: list[dict], arpa: list[str]) -> int | None:
    idx = [i for i, s in enumerate(sylls) if not s["light"] and any(arpa[k].endswith("1") for k in s["phones"])]
    return idx[0] if len(idx) == 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    args = ap.parse_args()
    g2p = english._g2p()
    names = [json.loads(l) for l in open(ROOT / "data/external/wikidata/pairs.jsonl", encoding="utf-8")]
    names = [o["en"] for o in names if o["split"] == "test" and o.get("in_cmudict")]
    random.Random(0).shuffle(names)
    vocab = []
    for w in COMMON + names:
        arpa = [p for p in g2p(w) if p.rstrip("012") in english.ARPA_IPA]
        nv = sum(p[-1].isdigit() for p in arpa)
        if 2 <= nv <= 4 and sum(p.endswith("1") for p in arpa) == 1 and w not in vocab:
            vocab.append(w)
    vocab = vocab[: len(COMMON) + args.n]

    rows = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for k, w in enumerate(vocab):
            arpa = [p for p in g2p(w) if p.rstrip("012") in english.ARPA_IPA]
            row = {"word": w}
            for sysname, flag in (("default", False), ("tone", True)):
                an = english.analyze(w, tone_aware=flag)[0]
                si = stressed_index(an["syllables"], an["phones"], arpa)
                hz = "".join(s["hanzi"] for s in an["syllables"])
                audio = tts(tmp, "Tingting", hz)
                res = score(audio, w)
                if res is None or si is None:
                    continue
                pitch = syllable_pitch(audio, res, an["syllables"])
                row[sysname] = {"hanzi": hz, "pinyin": " ".join(s["pinyin_mark"] for s in an["syllables"]),
                                "overall": res["overall"], "pitch": pitch, "stressed": si}
            an = english.analyze(w, tone_aware=False)[0]
            si = stressed_index(an["syllables"], an["phones"], arpa)
            audio = tts(tmp, "Samantha", w)
            res = score(audio, w)
            if res is not None and si is not None:
                row["english"] = {"pitch": syllable_pitch(audio, res, an["syllables"]), "stressed": si,
                                  "overall": res["overall"]}
            rows.append(row)
            if (k + 1) % 20 == 0:
                print(f"  {k + 1}/{len(vocab)}", flush=True)

    (OUT / "tone_eval.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                         encoding="utf-8")

    def stats(rs, key):
        hit, prom, ov = [], [], []
        for r in rs:
            d = r.get(key)
            if not d:
                continue
            p, si = d["pitch"], d["stressed"]
            valid = [(i, v) for i, v in enumerate(p) if v is not None]
            if len(valid) < 2 or p[si] is None:
                continue
            hit.append(max(valid, key=lambda x: x[1])[0] == si)
            prom.append(p[si] - np.mean([v for i, v in valid if i != si]))
            ov.append(d["overall"])
        return np.array(hit), np.array(prom), np.array(ov)

    rng = np.random.default_rng(0)

    def ci(v):
        return 1.96 * np.std([rng.choice(v, len(v)).mean() for _ in range(2000)])

    changed = [r for r in rows if r.get("default") and r.get("tone") and r["default"]["hanzi"] != r["tone"]["hanzi"]]
    lines = ["Tone-aware character choice · round-trip pitch on the English-stressed syllable",
             "hit = highest-pitch syllable is the English primary-stress syllable; "
             "prominence = stressed − other syllables (semitones)"]
    for label, rs in (("all words", rows), (f"words whose characters changed", changed)):
        lines.append(f"\n[{label}] n = {len(rs)}")
        for key in ("default", "tone", "english"):
            h, p, o = stats(rs, key)
            if len(h):
                lines.append(f"  {key:8s} hit {h.mean():.1%} ± {ci(h.astype(float)):.1%}   prominence {p.mean():+.2f} ± {ci(p):.2f} st"
                             f"   phoneme overall {o.mean():.1f}   (n={len(h)})")
    lines.append("\nexamples (changed):")
    for r in changed[:20]:
        lines.append(f"  {r['word']:12s} {r['default']['hanzi']:8s} → {r['tone']['hanzi']:8s} {r['tone']['pinyin']}")
    (OUT / "tone_eval.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
