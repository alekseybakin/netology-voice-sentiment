"""Telegram-бот принимает голосовые сообщения и отправляет аудио по HTTP."""

import logging
import os

import httpx
from telegram import Update
from telegram.error import TelegramError
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from audio_config import MAX_AUDIO_BYTES

LOGGER = logging.getLogger(__name__)


async def classify_audio(url: str, key: str, audio: bytes) -> dict:
    async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=10.0)) as client:
        response = await client.post(
            f"{url.rstrip('/')}/classify",
            content=audio,
            headers={"Content-Type": "application/octet-stream", "X-API-Key": key},
        )
    response.raise_for_status()
    result = response.json()
    if type(result.get("label")) is not int:
        raise ValueError("Сервер вернул некорректный класс.")
    return result


def format_result(result: dict) -> str:
    text = (
        f"Класс {result['label']} – {result['label_name']}\n"
        f"{result['explanation']}\n\n"
        f"Распознанный текст\n{result['transcript']}"
    )
    return text if len(text) <= 1800 else text[:1799] + "…"


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "Отправьте англоязычный голосовой отзыв или аудиофайл до 20 МБ. "
        "В ответ пришлю текст отзыва и его тональность."
    )


async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    media = message.voice or message.audio or message.document
    if media.file_size and media.file_size > MAX_AUDIO_BYTES:
        await message.reply_text("Аудиофайл превышает 20 МБ.")
        return
    try:
        file = await context.bot.get_file(media.file_id)
        audio = await file.download_as_bytearray()
        if len(audio) > MAX_AUDIO_BYTES:
            await message.reply_text("Аудиофайл превышает 20 МБ.")
            return
        settings = context.bot_data
        result = await classify_audio(settings["server_url"], settings["api_key"], bytes(audio))
        reply = format_result(result)
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        messages = {
            400: "Не удалось прочитать аудио. Попробуйте отправить другую запись.",
            413: "Аудиофайл превышает 20 МБ.",
            422: "В записи не удалось распознать речь.",
        }
        reply = messages.get(status, "Сервер временно недоступен.")
        LOGGER.warning("Классификация завершилась с кодом HTTP %d", status)
    except (
        TelegramError,
        httpx.RequestError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        LOGGER.warning("Обработка аудио завершилась ошибкой %s", type(error).__name__)
        reply = "Не удалось обработать аудио. Попробуйте ещё раз."
    await message.reply_text(reply)


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    api_key = os.getenv("CASE_API_KEY")
    if not token or not api_key:
        raise SystemExit("Задайте TELEGRAM_BOT_TOKEN и CASE_API_KEY.")
    logging.basicConfig(level=logging.WARNING)
    app = Application.builder().token(token).concurrent_updates(4).build()
    app.bot_data.update(
        api_key=api_key,
        server_url=os.getenv("SERVER_URL", "http://127.0.0.1:8000"),
    )
    private = filters.ChatType.PRIVATE
    app.add_handler(CommandHandler(["start", "help"], start, filters=private))
    app.add_handler(
        MessageHandler(
            private & (filters.VOICE | filters.AUDIO | filters.Document.AUDIO), handle_audio
        )
    )
    app.run_polling(allowed_updates=["message"])


if __name__ == "__main__":
    main()
