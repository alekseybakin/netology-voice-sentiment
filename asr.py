"""Распознавание речи из аудиофайла или бинарного потока."""

import argparse
from pathlib import Path


class InvalidAudio(ValueError):
    pass


class SpeechRecognizer:
    def __init__(self, language: str, model: str = "base"):
        from faster_whisper import WhisperModel

        self.language = language
        self.model = WhisperModel(model, device="cpu", compute_type="int8")

    def transcribe(self, audio) -> str:
        from av.error import FFmpegError

        try:
            segments, _ = self.model.transcribe(
                audio,
                language=self.language,
                vad_filter=True,
                beam_size=3,
                condition_on_previous_text=False,
            )
            return " ".join(segment.text.strip() for segment in segments).strip()
        except (FFmpegError, IndexError) as error:
            raise InvalidAudio("Не удалось прочитать аудиодорожку.") from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Преобразовать аудио в текст.")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--language", choices=("ru", "en"), required=True)
    parser.add_argument("--model", default="base")
    args = parser.parse_args()
    if not args.audio.is_file():
        parser.error(f"Файл не найден: {args.audio}")
    try:
        text = SpeechRecognizer(args.language, args.model).transcribe(str(args.audio))
    except InvalidAudio as error:
        parser.exit(2, f"{error}\n")
    if not text:
        parser.exit(3, "Речь не обнаружена.\n")
    print(text)


if __name__ == "__main__":
    main()
