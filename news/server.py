"""Локальный HTTP-сервис. Запуск из корня проекта через uvicorn."""
from contextlib import asynccontextmanager
import json
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, UploadFile
from safetensors.torch import load_file
import torch

from news.asr import MAX_BYTES, load_asr, transcribe
from news.models import (NAMES, TextCNN, bert_inputs, cnn_inputs, normalize,
                         probabilities, rubert)


def load_predictor(path=Path("results")):
    name = json.loads((path / "selected.json").read_text())["model"]
    if name == "TF-IDF + LR":
        import joblib

        model = joblib.load(path / "linear.joblib")
        return name, lambda texts: model.predict_proba(texts)[:, 1]
    if name == "RuBERT-tiny2":
        tokenizer, model = rubert()
        encode = lambda texts: bert_inputs(texts, tokenizer)
    elif name == "TextCNN":
        vocab = json.loads((path / "vocab.json").read_text())
        model = TextCNN(len(vocab) + 2)
        encode = lambda texts: cnn_inputs(texts, vocab)
    else:
        raise ValueError(f"Неизвестная модель {name}")
    weights = load_file(path / "weights.safetensors")
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if params.keys() != weights.keys():
        raise ValueError("Неполный набор параметров")
    with torch.no_grad():
        for key, param in params.items():
            param.copy_(weights[key])
    return name, lambda texts: probabilities(model, encode(texts))


@asynccontextmanager
async def lifespan(app):
    app.state.asr = load_asr()
    app.state.name, app.state.predict = load_predictor()
    yield


app = FastAPI(lifespan=lifespan)
lock = Lock()


@app.get("/health")
def health():
    return {"model": app.state.name}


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
            "score_fake": score, "model": app.state.name}
