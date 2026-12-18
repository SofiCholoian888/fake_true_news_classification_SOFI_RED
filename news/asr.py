"""Локальное распознавание коротких голосовых сообщений."""
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

from vosk import KaldiRecognizer, Model, SetLogLevel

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


def load_asr():
    SetLogLevel(-1)
    return Model(str(prepare()))


def transcribe(audio, model):
    if not audio or len(audio) > MAX_BYTES:
        raise ValueError("Нужно непустое аудио до 5 МБ.")
    try:
        pcm = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "pipe",
             "-f", "ogg", "-i", "pipe:0", "-t", str(MAX_SECONDS + 1), "-ac", "1",
             "-ar", str(RATE), "-f", "s16le", "pipe:1"],
            input=audio, capture_output=True, check=True, timeout=30,
        ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Не удалось прочитать OGG. Запишите голосовое заново.") from exc
    if len(pcm) > RATE * 2 * MAX_SECONDS:
        raise ValueError("Запишите сообщение до одной минуты.")
    recognizer = KaldiRecognizer(model, RATE)
    parts = []
    for pos in range(0, len(pcm), 8000):
        if recognizer.AcceptWaveform(pcm[pos:pos + 8000]):
            parts.append(json.loads(recognizer.Result())["text"])
    parts.append(json.loads(recognizer.FinalResult())["text"])
    text = " ".join(filter(None, parts)).strip()
    if not text:
        raise ValueError("Не удалось распознать речь. Повторите заголовок по-русски.")
    return text


if __name__ == "__main__":
    print(transcribe(Path("demo/voice.ogg").read_bytes(), load_asr()))
