"""Локальное распознавание коротких голосовых сообщений."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np

MODEL = Path("models/vosk-model-small-ru-0.22")
SHA256 = "961d5ff98a17f4aa6de69864d0aa71fa5bac682301d2b5d17a3f24c5c99a46d4"
MAX_BYTES = 5 * 1024 * 1024
MAX_SECONDS = 60
RATE = 16000


def prepare():
    if not MODEL.exists():
        MODEL.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=MODEL.parent) as tmp:
            archive = Path(tmp) / "model.zip"
            urlretrieve(f"https://alphacephei.com/vosk/models/{MODEL.name}.zip", archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
                raise RuntimeError("Не совпала контрольная сумма модели Vosk")
            with ZipFile(archive) as z:
                z.extractall(tmp)
            (Path(tmp) / MODEL.name).rename(MODEL)
    return MODEL


WHISPER_REVISION = "536b0662742c02347bc0e980a01041f333bce120"


def load_asr(engine=None):
    engine = engine or os.getenv("NEWS_ASR", "whisper")
    if engine == "whisper":
        from faster_whisper import WhisperModel

        return WhisperModel(os.getenv("WHISPER_PATH", "Systran/faster-whisper-small"),
                            revision=WHISPER_REVISION, device="cpu", compute_type="int8")
    if engine != "vosk":
        raise ValueError("NEWS_ASR должен быть whisper или vosk")

    from vosk import Model, SetLogLevel

    SetLogLevel(-1)
    return Model(str(prepare()))


def decode(audio):
    if not audio or len(audio) > MAX_BYTES:
        raise ValueError("Нужно непустое аудио до 5 МБ.")
    # Telegram даёт OGG/Opus, MediaRecorder в Chrome и Edge — WebM/Opus.
    container = "matroska" if audio.startswith(b"\x1a\x45\xdf\xa3") else "ogg"
    try:
        pcm = subprocess.run(
            [os.getenv("NEWS_FFMPEG", "ffmpeg"), "-nostdin", "-v", "error", "-protocol_whitelist", "pipe",
             "-f", container, "-i", "pipe:0", "-t", str(MAX_SECONDS + 1), "-ac", "1",
             "-ar", str(RATE), "-f", "s16le", "pipe:1"],
            input=audio, capture_output=True, check=True, timeout=30,
        ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Не удалось прочитать OGG или WebM. Запишите голосовое заново.") from exc
    if len(pcm) > RATE * 2 * MAX_SECONDS:
        raise ValueError("Запишите сообщение до одной минуты.")
    if not pcm:
        raise ValueError("Запись не содержит звука.")
    return pcm


def vosk_text(pcm, model):
    from vosk import KaldiRecognizer

    recognizer = KaldiRecognizer(model, RATE)
    parts = []
    for pos in range(0, len(pcm), 8000):
        if recognizer.AcceptWaveform(pcm[pos:pos + 8000]):
            parts.append(json.loads(recognizer.Result())["text"])
    parts.append(json.loads(recognizer.FinalResult())["text"])
    return " ".join(filter(None, parts)).strip()


def transcribe(audio, model):
    pcm = decode(audio)
    if not hasattr(model, "transcribe"):
        text = vosk_text(pcm, model)
    else:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        segments, _ = model.transcribe(
            samples, language="ru", task="transcribe", beam_size=5,
            temperature=0.0, condition_on_previous_text=False,
            vad_filter=True, vad_parameters={"min_speech_duration_ms": 150,
                                             "speech_pad_ms": 350},
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
    if not any(char.isalnum() for char in text):
        raise ValueError("Не удалось распознать речь. Повторите заголовок по-русски.")
    return text


if __name__ == "__main__":
    print(transcribe(Path("demo/voice.ogg").read_bytes(), load_asr()))
