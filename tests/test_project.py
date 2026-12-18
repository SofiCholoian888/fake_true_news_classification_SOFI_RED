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


def test_deep_models_ignore_padding():
    import torch
    from news.deep import SubwordCNN

    torch.manual_seed(58)
    cnn = SubwordCNN(torch.nn.Embedding(50, 16)).eval()
    tokens = torch.tensor([[1, 5, 6, 2]])
    padded = torch.tensor([[1, 5, 6, 2, 0, 0, 0]])
    with torch.inference_mode():
        a = cnn(tokens, tokens.ne(0))
        b = cnn(padded, padded.ne(0))
    torch.testing.assert_close(a, b)


def test_paired_estimate_and_wer():
    from news.audit import paired_interval, word_edits

    _, _, test = read_data()
    assert word_edits("Новая станция метро", "новую станцию метро") == (2, 3)
    assert word_edits("Ёлка, на площади!", "елка на площади") == (0, 3)
    assert word_edits("Три новых станции", "") == (3, 3)
    np.testing.assert_array_equal(paired_interval(test, test.label, test.label, 20), [0, 0])


def test_blend_matches_individual_predictions():
    from news.predict import BLENDS, combine

    name = json.loads(Path("results/selected.json").read_text())["model"]
    scores = pd.read_csv("results/test_predictions.csv")
    if name in BLENDS:
        np.testing.assert_allclose(combine(scores, BLENDS[name]), scores[name], atol=1e-6)


def test_asr_audit_matches_validation():
    from news.voice_eval import sample

    expected = sample()
    recorded = pd.read_csv("data/vosk_val.csv")
    np.testing.assert_array_equal(recorded.parent_id, expected.parent_id)
    np.testing.assert_array_equal(recorded.reference, expected.text_tts)
    assert recorded.text.notna().all()


def test_saved_validation_and_speech():
    from news.predict import BERT, CNN, LR, component_scores, load_models

    _, val, _ = read_data()
    models = load_models(Path("results"), [LR, CNN, BERT])
    best = pd.read_csv("results/validation.csv").groupby("model").macro_f1.max()
    for name, scores in component_scores(models, val.input).items():
        score = f1_score(val.label, scores >= .5, average="macro")
        assert score == pytest.approx(best[name])
    pilot = pd.read_csv("results/voice_pilot.csv").set_index("ASR")
    assert set(pilot.index) == {"vosk_ru", "whisper_small"}
    assert (pilot.N == 900).all()


def test_silence(server):
    import subprocess
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                                    "anullsrc=r=16000:cl=mono", "-t", "2", "-c:a", "libopus",
                                    "-f", "ogg", "pipe:1"])
    response = server.post("/predict", files={"audio": ("silent.ogg", data)})
    assert response.status_code == 400
    assert "речь" in response.json()["detail"]


def test_exact_group_permutation():
    from itertools import product
    from news.audit import permutation_p, _macro
    a = np.array([[2, 0, 0, 1], [0, 1, 2, 0], [1, 0, 0, 0]])
    b = np.array([[0, 2, 1, 0], [0, 1, 2, 0], [0, 1, 0, 0]])
    def statistic(mask):
        x = np.where(np.array(mask)[:, None], a, b).sum(0)
        return abs(_macro(x) - _macro((a+b).sum(0) - x))
    expected = np.mean([statistic(mask) >= statistic([0]*3)
                        for mask in product([0, 1], repeat=3)])
    assert permutation_p(a, b) == expected
    assert permutation_p(a, a) == 1


def test_weighted_scores_match_benchmark():
    from news.predict import BLENDS, WEIGHTED, KERNEL, combine, mix_scores
    table = pd.read_csv("results/test_predictions.csv")
    direct = mix_scores(table[KERNEL], table["LR + CNN + RuBERT"], .75)
    np.testing.assert_allclose(combine(table, BLENDS[WEIGHTED]), direct)
    np.testing.assert_allclose(table[WEIGHTED], direct)


def test_local_demo_page_and_browser_recording(server):
    import subprocess

    page = server.get("/")
    assert page.status_code == 200 and "Записать голос" in page.text
    assert server.get("/voice.ogg").content == VOICE
    recording = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-c:a", "copy", "-f", "webm", "pipe:1"],
        input=VOICE,
    )
    response = server.post("/predict", files={"audio": ("voice", recording, "audio/webm")})
    assert response.status_code == 200
    assert response.json()["text"] == json.loads(Path("demo/response.json").read_text())["text"]


def test_local_download_and_offline_cache(monkeypatch, tmp_path):
    import requests
    from unittest.mock import MagicMock
    from news.local import checksum, ensure_file

    path = tmp_path / "weights.bin"
    path.write_bytes(b"complete")
    expected = checksum(path)
    path.write_bytes(b"damaged")
    request = MagicMock()
    monkeypatch.setattr(requests, "get", request)
    response = request.return_value.__enter__.return_value
    response.iter_content.side_effect = [[b"broken"], [b"com", b"plete"]]
    with pytest.raises(RuntimeError, match="Контрольная сумма"):
        ensure_file("https://example.org/", path, expected)
    assert path.read_bytes() == b"damaged"
    ensure_file("https://example.org/", path, expected)
    assert path.read_bytes() == b"complete"
    ensure_file("https://example.org/", path, expected)
    assert request.call_count == 2
