import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from news import bot
from news.asr import MAX_BYTES
from news.server import app, load_predictor
from news.train import read_data

VOICE = Path("demo/voice.ogg").read_bytes()


def test_selection_and_export():
    _, _, test = read_data()
    history = pd.read_csv("results/validation.csv")
    name, predict = load_predictor()
    assert history.loc[history.macro_f1.idxmax(), "model"] == name
    saved = pd.read_csv("results/test_predictions.csv")
    np.testing.assert_array_equal(saved.parent_id, test.parent_id)
    np.testing.assert_allclose(predict(test.input), saved[name], atol=1e-5)
    scores = pd.read_csv("results/test_metrics.csv").set_index("model")
    for model in scores.index:
        f1 = f1_score(test.label, saved[model] >= 0.5, average="macro")
        assert scores.loc[model, "macro-F1"] == pytest.approx(f1)


@pytest.fixture(scope="module")
def server():
    with TestClient(app) as client:
        yield client


def test_demo(server):
    response = server.post("/predict", files={"audio": ("voice.ogg", VOICE)})
    assert response.status_code == 200
    data = response.json()
    expected = json.loads(Path("demo/response.json").read_text())
    assert data["text"] == expected["text"]
    assert data["class_name"] == expected["class_name"]
    assert data["model"] == server.get("/health").json()["model"]
    assert data["score_fake"] == pytest.approx(expected["score_fake"], abs=1e-5)


@pytest.mark.parametrize("audio,status", [(b"", 400), (b"bad", 400),
                                           (b"a" * (MAX_BYTES + 1), 413)])
def test_bad_input(server, audio, status):
    assert server.post("/predict", files={"audio": ("voice.ogg", audio)}).status_code == status


def test_telegram_handler_to_api(server, monkeypatch):
    # Telegram заменён заглушкой, весь HTTP-запрос передаётся ASGI-приложению.
    original = httpx.AsyncClient
    monkeypatch.setattr(bot.httpx, "AsyncClient",
                        lambda **kw: original(transport=httpx.ASGITransport(app=app), **kw))
    file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(VOICE)))
    context = SimpleNamespace(bot=SimpleNamespace(get_file=AsyncMock(return_value=file)))
    media = SimpleNamespace(file_id="demo", file_size=len(VOICE), duration=3)
    message = SimpleNamespace(voice=media, reply_text=AsyncMock())
    update = SimpleNamespace(effective_message=message)
    asyncio.run(bot.voice(update, context))
    context.bot.get_file.assert_awaited_once_with("demo")
    reply = message.reply_text.await_args.args[0]
    assert "метро" in reply and "Реальная новость" in reply
    media.duration = 61
    asyncio.run(bot.voice(update, context))
    assert "минуты" in message.reply_text.await_args.args[0]
    assert context.bot.get_file.await_count == 1
