"""Telegram-клиент. Аудио отправляется в FastAPI без записи на диск."""
import logging
import os
from urllib.parse import urlsplit

import httpx
from telegram.error import TelegramError
from telegram.ext import Application, CommandHandler, MessageHandler, filters

MAX_BYTES = 5 * 1024 * 1024
HELP = ("Пришлите голосовое сообщение на русском языке до минуты. "
        "Прочитайте один новостной заголовок. Можно отправить файл OGG.")


async def start(update, context):
    await update.effective_message.reply_text(HELP)


async def forward(audio):
    url = os.getenv("NEWS_SERVER", "http://127.0.0.1:8765").rstrip("/")
    local = urlsplit(url).hostname in {"127.0.0.1", "localhost", "::1"}
    async with httpx.AsyncClient(timeout=600, trust_env=not local) as client:
        response = await client.post(url + "/predict",
                                     files={"audio": ("voice.ogg", audio, "audio/ogg")})
    if response.status_code in (400, 413):
        return response.json()["detail"]
    response.raise_for_status()
    data = response.json()
    return (f"Распознано\n{data['text']}\n\nПрогноз модели — {data['class_name']}.\n"
            "Оценка по формулировке заголовка. Проверяйте факты по источникам.")


async def voice(update, context):
    message = update.effective_message
    media = message.voice or message.audio or message.document
    if (media.file_size or 0) > MAX_BYTES or (getattr(media, "duration", 0) or 0) > 60:
        await message.reply_text("Отправьте запись до минуты и до 5 МБ.")
        return
    try:
        file = await context.bot.get_file(media.file_id)
        answer = await forward(bytes(await file.download_as_bytearray()))
    except TelegramError:
        answer = "Не удалось скачать запись из Telegram. Отправьте её ещё раз."
    except (httpx.HTTPError, ValueError, KeyError):
        answer = "Сервер классификации недоступен. Попробуйте позже."
    await message.reply_text(answer)


def build_bot(token):
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler(["start", "help"], start))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO |
                                   filters.Document.FileExtension("ogg"), voice))
    app.add_handler(MessageHandler(filters.ALL, start))
    return app


if __name__ == "__main__":
    # Telegram Bot API включает токен в URL. Не логируем HTTP-запросы.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("token") or "").strip()
    if not token:
        raise SystemExit("Задайте TELEGRAM_BOT_TOKEN в окружении.")
    async def ready(application):
        print(f"Telegram @{application.bot.username} подключён", flush=True)

    application = build_bot(token)
    application.post_init = ready
    application.run_polling(allowed_updates=["message"])
