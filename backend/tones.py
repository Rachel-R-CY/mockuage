"""声调选字：同一个拼音有很多字，按"这个音节在外语里该有多突出"选声调合适的字。

- 英语：重读音节音高高、更响 → 优先第四声（高起、有力）或第一声（高平）；
  弱读音节 → 优先半三声 / 第二声（低、短、不突出）。
- 日语：每拍音高比较平，没有强弱重音 → 优先第一声。
- 只发辅音的灰色小字：不动（不念元音，声调无所谓）。
候选字表 hanzi_candidates.json 由 eval/build_hanzi_candidates.py 生成（音译常用字 + 常用字）。
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

CAND_PATH = Path(__file__).resolve().parent / "hanzi_candidates.json"
ENABLED = os.environ.get("MOCKUAGE_TONE_AWARE", "1") == "1"

PREF = {
    "stressed": [4, 1, 2, 3],
    "secondary": [1, 4, 2, 3],
    "unstressed": [3, 2, 1, 4],
    "flat": [1, 2, 4, 3],
}
TONE_STEP = 1.0  # 声调每往后排一位的代价
# 字的"中性"程度：音译用字读者熟悉、意思不抢戏；普通常用字有很强的字面意思（"骂肉""吼"），
# 只有声调至少好两位时才用。
RARE_TRANSLIT = 0.5  # 在音译里只出现过 1–2 次
NOT_TRANSLIT = 1.5  # 常用字，但没在音译里用过
NOT_DEFAULT = 0.2  # 换掉手写表默认字的代价

MARKS = {"a": "āáǎà", "o": "ōóǒò", "e": "ēéěè", "i": "īíǐì", "u": "ūúǔù", "v": "ǖǘǚǜ"}


@lru_cache(maxsize=1)
def candidates() -> dict[str, list]:
    if not CAND_PATH.exists():
        return {}
    return json.loads(CAND_PATH.read_text(encoding="utf-8"))


def tone_of(py: str, ch: str) -> int:
    for c in candidates().get(py, []):
        if c[0] == ch:
            return c[1]
    return 0


def pick(py: str, default: str, role: str, enabled: bool | None = None) -> tuple[str, int]:
    """返回 (字, 声调)。role ∈ PREF 或 "light"。"""
    if enabled is None:
        enabled = ENABLED
    if not enabled or role == "light" or role not in PREF:
        return default, tone_of(py, default)
    pref = PREF[role]
    best = None
    for ch, tone, translit, n, _rank in candidates().get(py, []):
        if tone not in pref:
            continue
        fam = 0.0 if ch == default or (translit and n >= 3) else RARE_TRANSLIT if translit else NOT_TRANSLIT
        cost = pref.index(tone) * TONE_STEP + fam + (0 if ch == default else NOT_DEFAULT)
        if best is None or cost < best[0]:
            best = (cost, ch, tone)
    if best is None:
        return default, tone_of(py, default)
    return best[1], best[2]


def mark(py: str, tone: int) -> str:
    """拼音 + 声调 → 带调号的拼音（lv → lǚ）。"""
    if not py or tone not in (1, 2, 3, 4):
        return py.replace("v", "ü")
    for v in "aoe":
        if v in py:
            i = py.index(v)
            break
    else:
        i = max(py.rfind(v) for v in "iuv")  # iu / ui 标在后一个元音上
    return (py[:i] + MARKS[py[i]][tone - 1] + py[i + 1:]).replace("v", "ü")


def english_role(stress: str | None, light: bool) -> str:
    if light or stress is None:
        return "light"
    return {"1": "stressed", "2": "secondary"}.get(stress, "unstressed")
