"""Одна консоль для локального сервера, браузера и Telegram."""
import argparse
import getpass
import hashlib
import json
import logging
import os
from pathlib import Path
import socket
import threading
import time
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_file(url, dest, digest):
    if dest.exists() and checksum(dest) == digest:
        return
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    print("Скачиваю", dest, flush=True)
    with requests.get(url, stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        size = 0
        with partial.open("wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                stream.write(chunk)
                size += len(chunk)
                if size // 2**20 % 25 == 0:
                    print(f"\r{size / 2**20:.1f} МБ", end="", flush=True)
    print(f"\r{size / 2**20:.1f} МБ")
    if checksum(partial) != digest:
        raise RuntimeError(f"Контрольная сумма {dest} не совпала. Повторите запуск.")
    partial.replace(dest)


def prepare_models():
    from news.contextual import ENCODERS
    from news.asr import WHISPER_REVISION
    from news.models import BERT_ID, REVISION

    manifest = json.loads((ROOT / "news/checksums.json").read_text())
    for directory, variable, (repo, revision) in [
        ("whisper", "WHISPER_PATH", ("Systran/faster-whisper-small", WHISPER_REVISION)),
        ("tiny", "RUBERT_PATH", (BERT_ID, REVISION)),
        ("base", "RUBERT_BASE_PATH", ENCODERS["RuBERT-base"]),
    ]:
        print("Проверяю", repo, flush=True)
        folder = ROOT / "models" / directory
        for filename, digest in manifest[directory].items():
            ensure_file(f"https://huggingface.co/{repo}/resolve/{revision}/{filename}",
                        folder / filename, digest)
        os.environ[variable] = str(folder)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["NEWS_ASR"] = "whisper"


def run_telegram(key):
    from news.bot import build_bot
    from telegram.error import Conflict, InvalidToken, TelegramError

    # Telegram включает токен в URL запроса. В локальной консоли печатаем только статус.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("telegram").setLevel(logging.CRITICAL)

    conflict = False

    async def connected(app):
        if (await app.bot.get_webhook_info()).url:
            raise RuntimeError("У бота активен webhook. Оставляю его без изменений.")
        print(f"Telegram @{app.bot.username} подключён. Отправьте голосовое.", flush=True)

    async def on_error(update, context):
        nonlocal conflict
        if isinstance(context.error, Conflict):
            conflict = True
            print("Конфликт Telegram. Остановите вторую копию бота и повторите запуск.")
            context.application.stop_running()
        else:
            print("Ошибка Telegram. Проверьте подключение к интернету.")

    try:
        app = build_bot(key)
        app.post_init = connected
        app.add_error_handler(on_error)
        app.run_polling(allowed_updates=["message"], bootstrap_retries=0, stop_signals=None)
    except (InvalidToken, ValueError):
        print("Telegram отклонил токен. Проверьте его в @BotFather.")
    except (TelegramError, RuntimeError):
        print("Не удалось подключиться к Telegram. Проверьте интернет и настройки webhook.")
    else:
        if not conflict:
            return True
    print("Демо в браузере остаётся доступным. Для остановки нажмите Ctrl+C.")
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Без Telegram")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    os.chdir(ROOT)
    url = f"http://{HOST}:{args.port}"
    with socket.socket() as check:
        try:
            check.bind((HOST, args.port))
        except OSError:
            raise SystemExit(f"Порт {args.port} занят. Проверьте, не запущена ли вторая копия.")
    os.environ["NEWS_SERVER"] = url
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    print("Первая загрузка моделей займёт около 1,3 ГБ. Затем они доступны без сети.", flush=True)
    import imageio_ffmpeg
    import uvicorn

    os.environ["NEWS_FFMPEG"] = imageio_ffmpeg.get_ffmpeg_exe()
    prepare_models()
    from news.server import app

    server = uvicorn.Server(uvicorn.Config(app, host=HOST, port=args.port, access_log=False))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        while not server.started:
            if not thread.is_alive():
                raise SystemExit("Ошибка запуска сервера. См. WINDOWS.md.")
            time.sleep(.2)
        print(f"Демо готово: {url}   |   Остановка: Ctrl+C", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        key = ""
        if not args.demo:
            key = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
            if not key:
                key = getpass.getpass("Вставьте токен @BotFather и нажмите Enter. "
                                      "Для демо без Telegram просто нажмите Enter: ").strip()
        if not key or not run_telegram(key):
            # Короткое ожидание позволяет Windows обработать Ctrl+C.
            while thread.is_alive():
                thread.join(timeout=.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.should_exit = True
        thread.join(timeout=10)


if __name__ == "__main__":
    main()
