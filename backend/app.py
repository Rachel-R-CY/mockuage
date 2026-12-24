"""华音 Huayin — FastAPI 后端.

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
from danger import DANGERS

ROOT = Path(__file__).resolve().parent.parent
PHRASEBOOK = json.loads((ROOT / "data" / "phrasebook.json").read_text(encoding="utf-8"))
ANALYZERS = {"en": english.analyze, "ja": japanese.analyze}

app = FastAPI(title="华音 Huayin", description="用母语的发音去念外语 — MVP (zh-cmn → en / ja)")


@app.on_event("startup")
def _warmup():
    # 后台预加载打分模型 (~1.2 GB) 和 G2P，避免第一次请求等待
    def run():
        english.analyze("hello")
        japanese.analyze("こんにちは")
        scoring.load_model()
    threading.Thread(target=run, daemon=True).start()


class TransliterateReq(BaseModel):
    text: str
    lang: str = "en"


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
    text, translated_from = req.text.strip(), None
    if not text:
        raise HTTPException(400, "请输入文本")
    # 输入中文 → 查内置常用句 (日语汉字句子除外：含假名的视为日语原文)
    if has_cjk_only(text) and (req.lang == "en" or lookup_phrase(text, req.lang)):
        p = lookup_phrase(text, req.lang)
        if not p:
            raise HTTPException(404, "MVP 只内置了常用句的中文→外语翻译，请从下拉列表选择，或直接输入外语原文")
        translated_from, text = p["zh"], p[req.lang]
    words = ANALYZERS[req.lang](text)
    if not words:
        raise HTTPException(400, "没有识别到可转写的内容")
    used = []
    for w in words:
        for s in w["syllables"]:
            for d in s["danger"]:
                if d not in used:
                    used.append(d)
    return {"lang": req.lang, "text": text, "translated_from": translated_from, "words": words,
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
