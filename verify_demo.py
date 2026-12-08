"""Локальная проверка обработчика Telegram, HTTP-сервера, ASR и модели."""

import argparse
import asyncio
import io
import json
import secrets
import wave
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import httpx
from werkzeug.serving import make_server

from asr import SpeechRecognizer
from audio_config import MAX_AUDIO_BYTES
from bot import handle_audio
from classifier import load_classifier
from server import DEFAULT_MODEL_DIR, create_app

DEMO_DIR = Path(__file__).resolve().parent / "demo"


def silent_audio() -> bytes:
    stream = io.BytesIO()
    with wave.open(stream, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(2 * 16000 * 2))
    return stream.getvalue()


class DemoTelegram:
    """Подставляет только скачивание файла и получение ответа Telegram."""

    def __init__(self, path):
        self.path = path
        self.replies = []

    async def get_file(self, file_id):
        assert file_id == self.path.name
        return self

    async def download_as_bytearray(self):
        return bytearray(self.path.read_bytes())

    async def reply_text(self, text):
        self.replies.append(text)

    async def classify(self, url, key):
        voice = SimpleNamespace(file_id=self.path.name, file_size=self.path.stat().st_size)
        message = SimpleNamespace(
            voice=voice, audio=None, document=None, reply_text=self.reply_text
        )
        update = SimpleNamespace(effective_message=message)
        context = SimpleNamespace(bot=self, bot_data={"server_url": url, "api_key": key})
        await handle_audio(update, context)
        assert len(self.replies) == 1
        return self.replies[0]


def check_http(url, key):
    headers = {"Content-Type": "application/octet-stream", "X-API-Key": key}
    with httpx.Client(timeout=30) as client:
        assert client.get(f"{url}/health").json() == {"status": "ok"}
        for title, request_headers, audio, expected in [
            ("Неверный ключ", {}, b"audio", 401),
            ("Неверный Content-Type", {"X-API-Key": key}, b"audio", 415),
            ("Пустой файл", headers, b"", 400),
            ("Повреждённое аудио", headers, b"invalid audio", 400),
            ("Речь отсутствует", headers, silent_audio(), 422),
            ("Слишком большой файл", headers, bytes(MAX_AUDIO_BYTES + 1), 413),
        ]:
            response = client.post(f"{url}/classify", headers=request_headers, content=audio)
            assert response.status_code == expected, (title, response.status_code, response.text)
            assert response.json()["error"]
            print(f"{title}: HTTP {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr-model", default="base")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    classifier = load_classifier(args.model_dir)
    recognizer = SpeechRecognizer(classifier.metadata["language"], args.asr_model)
    api_key = secrets.token_urlsafe(32)
    app = create_app(classifier, recognizer, api_key)
    server = make_server("127.0.0.1", 0, app)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    results = []
    try:
        for name, expected in [("negative", 0), ("positive", 1)]:
            telegram = DemoTelegram(DEMO_DIR / f"{name}.ogg")
            reply = asyncio.run(telegram.classify(url, api_key))
            assert reply.startswith(f"Класс {expected} – "), reply
            results.append({"file": telegram.path.name, "reply": reply})
            print(f"\n{telegram.path.name}\n{reply}\n")
        check_http(url, api_key)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    if args.output:
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
