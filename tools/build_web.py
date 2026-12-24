"""生成 GitHub Pages 在线版（纯前端，英语）：docs/app/

- docs/app/data/en.json      转写规则表、字表、声调候选字、危险音目录、常用句 —— 全部从 backend/ 的 Python 代码导出，
                             JS 只实现算法（docs/app/engine.js），数据只有一份来源
- docs/app/data/cmudict.json CMUdict 读音（每个词取第一个读音，和 g2p_en 一致）
- docs/app/{index.html, app.js, style.css}  从 frontend/ 复制，index.html 里插入在线版需要的脚本
运行：.venv/bin/python tools/build_web.py   （改了 backend/ 或 frontend/ 之后重新跑一次）
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
import english as E  # noqa: E402
import sentence  # noqa: E402
import tones  # noqa: E402
from danger import DANGERS  # noqa: E402

APP = ROOT / "docs" / "app"


def export_rules() -> dict:
    return {
        "ARPA_IPA": E.ARPA_IPA,
        "VOWELS": sorted(E.VOWELS),
        "NASAL_CODA": E.NASAL_CODA,
        "ONSET": E.ONSET,
        "DEASPIRATE": E.DEASPIRATE,
        "NUCLEUS": E.NUCLEUS,
        "FINAL_CODA": {f"{a}|{b}": v for (a, b), v in E.FINAL_CODA.items()},
        "STANDALONE": E.STANDALONE,
        "STANDALONE_HANZI": E.STANDALONE_HANZI,
        "APICAL": sorted(E.APICAL),
        "PALATAL": sorted(E.PALATAL),
        "FRONT_END": sorted(E.FRONT_END),
        "BACK_END": sorted(E.BACK_END),
        "HANZI": E.HANZI,
        "TONES": {"PREF": tones.PREF, "TONE_STEP": tones.TONE_STEP, "RARE_TRANSLIT": tones.RARE_TRANSLIT,
                  "NOT_TRANSLIT": tones.NOT_TRANSLIT, "NOT_DEFAULT": tones.NOT_DEFAULT,
                  "ENABLED": tones.ENABLED, "CANDIDATES": tones.candidates()},
        "SENTENCE": {"WEAK": {k: list(v) for k, v in sentence.WEAK.items()}, "OVERRIDES": sentence.OVERRIDES,
                     "ONES": sentence.ONES, "TENS": sentence.TENS, "NO_LINK": sorted(sentence.NO_LINK)},
        "DANGERS": {k: v for k, v in DANGERS.items() if v.get("lang") == "en"},
        "PHRASEBOOK": [{"zh": p["zh"], "en": p["en"], "scene": p.get("scene", "")}
                       for p in json.loads((ROOT / "data" / "phrasebook.json").read_text(encoding="utf-8"))
                       if p.get("en")],
    }


def export_cmudict() -> dict:
    import nltk
    out = {}
    for w, prons in nltk.corpus.cmudict.dict().items():
        if re.fullmatch(r"[a-z]+(?:'[a-z]+)?", w):
            out[w] = " ".join(prons[0])
    return out


def main():
    (APP / "data").mkdir(parents=True, exist_ok=True)
    rules = export_rules()
    (APP / "data" / "en.json").write_text(json.dumps(rules, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    cmu = export_cmudict()
    (APP / "data" / "cmudict.json").write_text(json.dumps(cmu, separators=(",", ":")), encoding="utf-8")
    for f in ("app.js", "style.css"):
        shutil.copy(ROOT / "frontend" / f, APP / f)
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    # 文件内容的哈希做版本号，更新后浏览器不会用旧缓存
    import hashlib
    h = hashlib.sha1()
    for f in ("engine.js", "static-api.js", "app.js", "style.css", "data/en.json"):
        h.update((APP / f).read_bytes())
    v = h.hexdigest()[:8]
    html = html.replace('href="/static/style.css"', f'href="style.css?v={v}"')
    html = html.replace('<script src="/static/app.js"></script>',
                        f'<script src="engine.js?v={v}"></script>\n<script src="static-api.js?v={v}"></script>\n'
                        f'<script src="app.js?v={v}"></script>')
    html = html.replace("<body>", '<body class="static-app">')
    (APP / "index.html").write_text(html, encoding="utf-8")
    for name in ("en.json", "cmudict.json"):
        print(f"docs/app/data/{name}: {(APP / 'data' / name).stat().st_size / 1e6:.1f} MB")
    print(f"cmudict words: {len(cmu)} · phrasebook (en): {len(rules['PHRASEBOOK'])}")


if __name__ == "__main__":
    main()
