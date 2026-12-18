"""Аудит базовой версии Vosk. Опционально установить piper-tts==1.4.2."""
from io import BytesIO
from pathlib import Path
import subprocess
from urllib.request import urlretrieve
import wave

import pandas as pd

from news.asr import load_asr, transcribe

VOICE_URL = ("https://huggingface.co/rhasspy/piper-voices/resolve/main/"
             "ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx")


def sample():
    val = pd.read_csv("data/val.csv")
    return val.groupby("label").sample(n=24, random_state=58).sort_values("parent_id")


def generate():
    from piper import PiperVoice

    recognizer = load_asr("vosk")
    path = Path("models/irina.onnx")
    for suffix in ("", ".json"):
        if not Path(str(path) + suffix).is_file():
            urlretrieve(VOICE_URL + suffix, str(path) + suffix)
    voice = PiperVoice.load(path)
    rows = []
    for row in sample().itertuples():
        buffer = BytesIO()
        with wave.open(buffer, "wb") as stream:
            voice.synthesize_wav(row.text_tts, stream)
        audio = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "48000",
             "-c:a", "libopus", "-b:a", "32k", "-f", "ogg", "pipe:1"],
            input=buffer.getvalue(),
        )
        try:
            text = transcribe(audio, recognizer)
        except ValueError:
            text = ""
        rows.append((row.parent_id, row.label, row.text_tts, text))
        print(len(rows), "/", 48, flush=True)
    pd.DataFrame(rows, columns=["parent_id", "label", "reference", "text"]).to_csv(
        "data/vosk_val.csv", index=False)


if __name__ == "__main__":
    generate()
