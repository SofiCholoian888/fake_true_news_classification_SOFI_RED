"""Локальный HTTP-сервис. Запуск из корня проекта через uvicorn."""
from contextlib import asynccontextmanager
from threading import Lock
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse

from news.asr import MAX_BYTES, load_asr, transcribe
from news.models import NAMES, normalize
from news.predict import load_predictor


@asynccontextmanager
async def lifespan(app):
    app.state.engine = os.getenv("NEWS_ASR", "whisper")
    app.state.asr = load_asr(app.state.engine)
    app.state.name, app.state.predict = load_predictor()
    yield


app = FastAPI(lifespan=lifespan)
lock = Lock()


DEMO = Path(__file__).resolve().parents[1] / "demo"


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(DEMO / "index.html")


@app.get("/voice.ogg", include_in_schema=False)
def example():
    return FileResponse(DEMO / "voice.ogg", media_type="audio/ogg")


@app.get("/health")
def health():
    return {"model": app.state.name, "asr": app.state.engine}


@app.post("/predict")
def predict(audio: UploadFile):
    raw = audio.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Аудио превышает 5 МБ.")
    with lock:
        try:
            text = transcribe(raw, app.state.asr)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        score = float(app.state.predict([normalize(text)])[0])
    label = int(score >= 0.5)
    return {"text": text, "label": label, "class_name": NAMES[label],
            "score_fake": score, "model": app.state.name, "asr": app.state.engine}
