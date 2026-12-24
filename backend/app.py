"""Mockuage — FastAPI 后端.

运行：  cd backend && ../.venv/bin/uvicorn app:app --port 8000
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import english
import japanese
import scoring
import translate
from danger import DANGERS

ROOT = Path(__file__).resolve().parent.parent
PHRASEBOOK = json.loads((ROOT / "data" / "phrasebook.json").read_text(encoding="utf-8"))
ANALYZERS = {"en": english.analyze, "ja": japanese.analyze}

app = FastAPI(title="Mockuage", description="用母语的发音去念外语 — MVP (zh-cmn → en / ja)")


@app.on_event("startup")
def _warmup():
    # 后台预加载打分模型 (~1.2 GB) 和 G2P，避免第一次请求等待
    def run():
        steps = [lambda: english.analyze("hello"), lambda: japanese.analyze("こんにちは"), scoring.load_model]
        if translate.available("en"):
            steps.append(lambda: translate.zh_to("你好", "en"))  # 英语翻译模型小，顺便预加载；日语 (1.9 GB) 用到时再加载
        for step in steps:  # 每一步单独 try：一步失败不影响后面的预加载，请求时还会按需加载
            try:
                step()
            except Exception as e:  # noqa: BLE001
                print(f"[warmup] {e!r}", flush=True)
    threading.Thread(target=run, daemon=True).start()


class TransliterateReq(BaseModel):
    text: str
    lang: str = "en"
    src: str | None = None  # "zh"：输入的是中文，先翻译；"target"：输入的就是外语原文；None：自动判断


def lookup_phrase(text: str, lang: str) -> dict | None:
    t = text.strip().rstrip("。！？!?，, ")
    for p in PHRASEBOOK:
        if p["zh"].rstrip("。！？!?，, ") == t and p.get(lang):
            return p
    return None


def has_cjk_only(text: str) -> bool:
    return any("一" <= c <= "鿿" for c in text) and not any(
        "぀" <= c <= "ヿ" for c in text)


@app.post("/api/transliterate")
def transliterate(req: TransliterateReq):
    if req.lang not in ANALYZERS:
        raise HTTPException(400, "lang 只支持 en / ja")
    text, translated_from, translation = req.text.strip(), None, None
    if not text:
        raise HTTPException(400, "请输入文本")
    src = req.src or ("zh" if has_cjk_only(text) and (req.lang == "en" or lookup_phrase(text, req.lang)) else "target")
    if src == "zh":
        # 中文输入：先查人工核对过的常用句，查不到再用本地翻译模型，并回译给用户核对意思
        p = lookup_phrase(text, req.lang)
        if p:
            translation = {"source": p["zh"], "text": p[req.lang], "back": None, "engine": "phrasebook"}
        elif translate.available(req.lang):
            translation = {"source": text, **translate.zh_to(text, req.lang)}
        else:
            raise HTTPException(503, "翻译模型还没下载（见 README），请从常用句里选，或直接输入外语原文")
        translated_from, text = translation["source"], translation["text"]
    words = ANALYZERS[req.lang](text)
    if not words:
        raise HTTPException(400, "没有识别到可转写的内容")
    used = []
    for w in words:
        for s in w["syllables"]:
            for d in s["danger"]:
                if d not in used:
                    used.append(d)
    return {"lang": req.lang, "text": text, "translated_from": translated_from, "translation": translation, "words": words,
            "dangers": {d: DANGERS[d] for d in used}}


@app.post("/api/score")
async def score(text: str = Form(...), lang: str = Form("en"), audio: UploadFile = File(...)):
    if lang not in ANALYZERS:
        raise HTTPException(400, "lang 只支持 en / ja")
    words = ANALYZERS[lang](text)
    raw = await audio.read()
    try:
        res = scoring.score(raw, words)
    except Exception as e:  # ffmpeg 解码失败等
        raise HTTPException(400, f"音频处理失败：{e}")
    if "error" in res:
        raise HTTPException(400, res["error"])
    return res


@app.get("/api/phrasebook")
def phrasebook():
    return PHRASEBOOK


@app.get("/api/dangers")
def dangers():
    return DANGERS


@app.get("/api/health")
def health():
    return {"ok": True, "model_loaded": scoring.load_model.cache_info().currsize > 0}


app.mount("/static", StaticFiles(directory=ROOT / "frontend"), name="static")


@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html")
