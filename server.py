"""Сервер принимает аудио, распознаёт речь и возвращает целочисленный класс."""

import hmac
import io
import os
from pathlib import Path
from threading import Lock

from flask import Flask, jsonify, request

from asr import InvalidAudio, SpeechRecognizer
from audio_config import MAX_AUDIO_BYTES
from classifier import Classifier, load_classifier

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "artifacts" / "best_model"


def create_app(predictor: Classifier, recognizer: SpeechRecognizer, api_key: str) -> Flask:
    if not api_key:
        raise ValueError("Ключ сервера не может быть пустым.")
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_AUDIO_BYTES
    inference_lock = Lock()
    secret = api_key.encode("utf-8")

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="Размер файла превышает 20 МБ."), 413

    @app.post("/classify")
    def classify():
        supplied_key = request.headers.get("X-API-Key", "").encode("utf-8")
        if not hmac.compare_digest(supplied_key, secret):
            return jsonify(error="Неверный ключ сервера."), 401
        if request.mimetype != "application/octet-stream":
            return jsonify(error="Ожидается application/octet-stream."), 415
        audio = request.get_data(cache=False)
        if not audio:
            return jsonify(error="Аудиофайл пуст."), 400
        with inference_lock:
            try:
                transcript = recognizer.transcribe(io.BytesIO(audio))
            except InvalidAudio as error:
                return jsonify(error=str(error)), 400
            if not transcript:
                return jsonify(error="Речь не обнаружена."), 422
            label = predictor.predict(transcript)
        info = predictor.metadata["labels"][label]
        return jsonify(
            label=label,
            label_name=info["name"],
            explanation=info["explanation"],
            transcript=transcript,
        )

    return app


def build_app() -> Flask:
    api_key = os.environ.get("CASE_API_KEY")
    if not api_key:
        raise SystemExit("Задайте CASE_API_KEY.")
    predictor = load_classifier(Path(os.environ.get("MODEL_DIR", DEFAULT_MODEL_DIR)))
    recognizer = SpeechRecognizer(predictor.metadata["language"], os.getenv("ASR_MODEL", "base"))
    return create_app(predictor, recognizer, api_key)


def main() -> None:
    from waitress import serve

    serve(
        build_app(),
        host=os.getenv("SERVER_HOST", "127.0.0.1"),
        port=int(os.getenv("SERVER_PORT", "8000")),
    )


if __name__ == "__main__":
    main()
