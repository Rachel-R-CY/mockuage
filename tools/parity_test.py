"""在线版 (docs/app/engine.js) 和 Python 后端 (backend/english.py) 的一致性测试。

取 CMUdict 里随机 N 个词 + 常用句里的词，分别用两边转写，逐字段比较（汉字、拼音、调号、轻音节、音素、危险音）。
两边用同一份 CMUdict 读音（Python 这边直接用 CMUdict 第一个读音，避开 g2p_en 的同形词消歧），所以应该 100% 一致。
运行：.venv/bin/python tools/parity_test.py [--n 5000]
"""
import argparse, json, random, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
import english as E  # noqa: E402

def py_word(word, arpa0):
    arpa = [p for p in arpa0 if re.sub(r"\d", "", p) in E.ARPA_IPA]
    phones = [(re.sub(r"\d", "", p), (re.findall(r"\d", p) or ["1"])[0]) for p in arpa]
    sylls = E.transliterate_arpa(arpa)
    pl = [{"ipa": E.to_ipa(b, st, k == len(phones) - 1), "danger": E.phone_dangers(phones, k)} for k, (b, st) in enumerate(phones)]
    out = []
    for s in sylls:
        d = []
        for k in range(s["start"], s["end"]):
            for x in pl[k]["danger"]:
                if x not in d: d.append(x)
        if s["light"] and phones[s["start"]][0] not in ("N", "NG", "M", "L", "R"): d.append("cluster")
        out.append([s["hanzi"], s["pinyin"], s["pinyin_mark"], s["tone"], s["light"], d])
    return {"ipa": "".join(p["ipa"] for p in pl), "sylls": out}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=5000); a = ap.parse_args()
    cmu = json.loads((ROOT / "docs/app/data/cmudict.json").read_text())
    words = sorted(cmu); random.Random(1).shuffle(words)
    extra = [w.lower() for p in json.loads((ROOT / "docs/app/data/en.json").read_text())["PHRASEBOOK"]
             for w in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", p["en"])]
    words = list(dict.fromkeys(extra + words[: a.n]))
    js = r"""
const fs=require('fs'), E=require('./docs/app/engine.js');
const R=JSON.parse(fs.readFileSync('docs/app/data/en.json')), C=JSON.parse(fs.readFileSync('docs/app/data/cmudict.json'));
E.init(R,C); const words=JSON.parse(fs.readFileSync(0)); const out={};
for (const w of words){ const r=E.analyze(w).words[0]; if(!r) continue;
  out[w]={ipa:r.phones.map(p=>p.ipa).join(''), sylls:r.syllables.map(s=>[s.hanzi,s.pinyin,s.pinyin_mark,s.tone,s.light,s.danger])}; }
process.stdout.write(JSON.stringify(out));"""
    res = subprocess.run(["node", "-e", js], input=json.dumps(words), capture_output=True, text=True, cwd=ROOT)
    if res.returncode: print(res.stderr); sys.exit(1)
    jsout = json.loads(res.stdout)
    bad = []
    for w in words:
        p = py_word(w, cmu[w].split())
        if jsout.get(w) != p: bad.append((w, p, jsout.get(w)))
    print(f"words: {len(words)} · mismatches: {len(bad)} · agreement {1 - len(bad) / len(words):.2%}")
    for w, p, j in bad[:10]:
        print(" ", w, "\n    py:", p, "\n    js:", j)
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
