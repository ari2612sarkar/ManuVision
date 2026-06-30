"""TalapatraAI server - FastAPI app serving the chat UI + inference API.

Run from the project root:
    uvicorn app.server:app --host 0.0.0.0 --port 8000
or:
    python app/server.py
"""
from __future__ import annotations

import sys
import random
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from app.chatbot import ManuscriptBot          # noqa: E402
from manuscript.infer import ManuscriptPipeline  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
SAMPLE_DIRS = [ROOT / "data" / "samples",
               ROOT / "data" / "synthetic" / "leaves" / "val" / "images",
               ROOT / "data" / "raw" / "sharada_bhagavadgita"]

bot: ManuscriptBot | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global bot
    pipeline = ManuscriptPipeline(ROOT / "models")
    bot = ManuscriptBot(pipeline)
    print(f"[talapatra] models loaded on {pipeline.dev}", flush=True)
    yield


app = FastAPI(title="TalapatraAI", lifespan=lifespan)


def _decode_upload(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    if max(img.shape[:2]) > 4096:  # keep memory sane
        s = 4096 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


@app.post("/api/chat")
async def chat(message: str = Form(""),
               session_id: str = Form("default"),
               image: UploadFile | None = File(None)):
    img = None
    if image is not None:
        img = _decode_upload(await image.read())
        if img is None:
            return JSONResponse({"text": "I couldn't read that image file - "
                                 "PNG or JPG please.", "images": []})
    try:
        return JSONResponse(bot.handle(session_id, message, img))
    except Exception as e:  # noqa: BLE001 - surface errors as chat replies
        return JSONResponse({"text": f"Something went wrong on my side: "
                             f"`{type(e).__name__}: {e}`", "images": []})


@app.post("/api/sample")
async def sample(session_id: str = Form("default")):
    candidates: list[Path] = []
    for d in SAMPLE_DIRS:
        if d.exists():
            candidates += [p for p in d.iterdir()
                           if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    if not candidates:
        return JSONResponse({"text": "No sample images found on the server.",
                             "images": []})
    path = random.choice(candidates)
    img = cv2.imread(str(path))
    reply = bot.handle(session_id, "", img)
    from app.chatbot import _b64
    reply["images"] = [{"title": f"Sample: {path.name}",
                        "data_url": _b64(img)}] + reply["images"]
    return JSONResponse(reply)


@app.get("/api/health")
async def health():
    return {"status": "ok", "device": str(bot.pipeline.dev) if bot else "loading"}


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.server:app", host="0.0.0.0", port=8000)
