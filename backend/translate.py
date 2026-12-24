"""中文 → 外语翻译 + 回译（本地开源模型，不需要 API key）。

用户不会外语，所以主要输入是中文：先翻译成目标语言，再把译文译回中文给用户核对意思。
- 英语：Helsinki-NLP opus-mt-zh-en（翻译）/ opus-mt-en-zh（回译），MarianMT，各约 300 MB
- 日语：facebook/m2m100_418M（一个模型做两个方向），约 1.9 GB
模型放在 models/（不进 git），由 README 里的 curl 命令下载；第一次用到时才加载。
"""
from __future__ import annotations

import os
import threading
from functools import lru_cache
from pathlib import Path

MODELS = Path(os.environ.get("MOCKUAGE_MT_DIR", Path(__file__).resolve().parent.parent / "models"))
_lock = threading.Lock()

# 目标语言 → (正向引擎, 回译引擎)。引擎：("marian", 目录) 或 ("m2m", 目录, 源语言, 目标语言)
ENGINES = {
    "en": (("marian", "opus-mt-zh-en"), ("marian", "opus-mt-en-zh")),
    "ja": (("m2m", "m2m100_418M", "zh", "ja"), ("m2m", "m2m100_418M", "ja", "zh")),
}
ENGINE_NAME = {"en": "opus-mt-zh-en", "ja": "m2m100_418M"}


def available(lang: str) -> bool:
    return lang in ENGINES and all((MODELS / e[1] / "config.json").exists() for e in ENGINES[lang])


@lru_cache(maxsize=4)
def _load(kind: str, name: str):
    import torch  # noqa: F401
    path = MODELS / name
    if kind == "marian":
        from transformers import MarianMTModel, MarianTokenizer
        return MarianTokenizer.from_pretrained(path), MarianMTModel.from_pretrained(path).eval()
    from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
    return M2M100Tokenizer.from_pretrained(path), M2M100ForConditionalGeneration.from_pretrained(path).eval()


def _run(engine: tuple, texts: list[str]) -> list[str]:
    import torch
    kind, name = engine[0], engine[1]
    with _lock:  # 防止预加载线程和请求线程同时加载同一个模型
        tok, model = _load(kind, name)
    kw = {"num_beams": 4, "max_length": 160}
    if kind == "m2m":
        tok.src_lang = engine[2]
        kw["forced_bos_token_id"] = tok.get_lang_id(engine[3])
    with torch.inference_mode():
        batch = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
        out = model.generate(**batch, **kw)
    return [s.strip() for s in tok.batch_decode(out, skip_special_tokens=True)]


def translate(texts: list[str], lang: str, back: bool = False) -> list[str]:
    """zh → lang；back=True 时 lang → zh。"""
    return _run(ENGINES[lang][1 if back else 0], texts)


def zh_to(text: str, lang: str) -> dict:
    out = translate([text], lang)[0]
    return {"text": out, "back": translate([out], lang, back=True)[0], "engine": ENGINE_NAME[lang]}
