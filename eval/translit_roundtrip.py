"""阶段 2 · 往返可懂度评估 (round-trip intelligibility)：谐音念出来像不像英语？

和官方译名比较只是代理指标：人名音译按拼写、会省略辅音，不等于读音接近。
这里直接测产品目标：
  谐音汉字 → macOS 中文语音 (Tingting) 念出来 → 用 App 的打分器对照英语目标音素打分
分数越高，说明"照着谐音念"越接近英语原词。

对比系统：修复前的手写规则 (hand_v1) / 手写规则 / 混合 (hybrid) / 纯学习 (learned) / 官方译名 (gold，仅人名)。
hand_v1 来自 eval/_v1/（阶段 2 规则修复前的 english.py，由 git 历史导出，不进仓库）。
需要：macOS `say`，以及正在运行的本地服务 (./run.sh，http://127.0.0.1:8000)。
运行：.venv/bin/python eval/translit_roundtrip.py [--n 200]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "eval"))
from english import ARPA_IPA, _g2p, transliterate_arpa  # noqa: E402
from translit_learn import MODEL_OUT, PAIRS, Learned  # noqa: E402

API = "http://127.0.0.1:8000/api/score"
OUT = ROOT / "eval" / "results"


def score(tmp: Path, hanzi: str, english: str) -> float | None:
    wav = tmp / "x.aiff"
    subprocess.run(["say", "-v", "Tingting", "-o", str(wav), hanzi], check=True)
    r = subprocess.run(["curl", "-s", "-X", "POST", API, "--form-string", f"text={english}",
                        "--form-string", "lang=en", "-F", f"audio=@{wav}"], capture_output=True, text=True)
    try:
        return float(json.loads(r.stdout)["overall"])
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    m = json.loads(MODEL_OUT.read_text(encoding="utf-8"))
    learned = Learned({tuple(k.split("|")): v for k, v in m["theta"].items()}, m["hanzi"], m["lambda"])
    sys.path.insert(0, str(ROOT / "eval" / "_v1"))
    import english_v1
    systems = {
        "hand_v1": lambda a: "".join(s["hanzi"] for s in english_v1.transliterate_arpa(a)),
        "hand": lambda a: "".join(s["hanzi"] for s in transliterate_arpa(a, weight=0.0)),
        "hybrid": lambda a: "".join(s["hanzi"] for s in transliterate_arpa(a, weight=m["hybrid_weight"])),
        "learned": lambda a: "".join(s["hanzi"] for s in learned.decode(a)),
    }

    test = [json.loads(l) for l in open(PAIRS, encoding="utf-8")]
    test = [o for o in test if o["split"] == "test"]
    random.Random(0).shuffle(test)
    names = test[: args.n]

    pb = json.loads((ROOT / "data" / "phrasebook.json").read_text(encoding="utf-8"))
    items = pb if isinstance(pb, list) else [x for v in pb.values() for x in (v if isinstance(v, list) else [v])]
    g2p = _g2p()
    words = []
    for it in items:
        for w in re.findall(r"[A-Za-z']+", (it.get("en") or "") if isinstance(it, dict) else ""):
            if w.lower() not in [x[0] for x in words]:
                words.append((w.lower(), [p for p in g2p(w) if re.sub(r"\d", "", p) in ARPA_IPA]))

    rows = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for k, o in enumerate(names):
            hz = {name: f(o["arpa"]) for name, f in systems.items()}
            hz["gold"] = o["gold"][0]["zh"]
            rows.append({"set": "names", "en": o["en"], **{f"{s}_hz": h for s, h in hz.items()},
                         **{s: score(tmp, h, o["en"]) for s, h in hz.items()}})
            if (k + 1) % 25 == 0:
                print(f"  names {k + 1}/{len(names)}", flush=True)
        for w, a in words:
            hz = {name: f(a) for name, f in systems.items()}
            rows.append({"set": "phrasebook", "en": w, **{f"{s}_hz": h for s, h in hz.items()},
                         **{s: score(tmp, h, w) for s, h in hz.items()}})

    (OUT / "translit_roundtrip.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                                  encoding="utf-8")
    lines = ["Round-trip intelligibility: Mandarin TTS reads the sound-alike, the app scores it against the English target",
             "(mean overall score 0–100, higher = closer to English; ± = 95% bootstrap CI)"]
    rng = np.random.default_rng(0)
    for st in ("names", "phrasebook"):
        rs = [r for r in rows if r["set"] == st]
        sys_ = ["hand", "hand_v1", "hybrid", "learned"] + (["gold"] if st == "names" else [])
        rs = [r for r in rs if all(r[s] is not None for s in sys_)]
        lines.append(f"\n[{st}] n = {len(rs)}")
        for s in sys_:
            v = np.array([r[s] for r in rs])
            boots = [rng.choice(v, len(v)).mean() for _ in range(2000)]
            lines.append(f"  {s:8s} {v.mean():6.1f}  ± {1.96 * np.std(boots):4.1f}")
        h = np.array([r["hand"] for r in rs])
        for s in sys_[1:]:
            d = np.array([r[s] for r in rs]) - h
            boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            lines.append(f"  {s} − hand: {d.mean():+5.1f}  95% CI [{lo:+.1f}, {hi:+.1f}]  "
                         f"(better {np.mean(d > 0):.0%} / same {np.mean(d == 0):.0%} / worse {np.mean(d < 0):.0%})")
    (OUT / "translit_roundtrip.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
