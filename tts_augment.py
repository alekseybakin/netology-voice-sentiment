"""Синтезирует отзывы из train и получает их варианты через Whisper."""

import hashlib
import io
import json
import platform
import re
import shutil
import subprocess
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

SOURCE_URL = "https://www.cs.cornell.edu/people/pabo/movie-review-data/rt-polaritydata.tar.gz"
NEGATIONS = {"not", "no", "never", "neither", "nor", "nothing", "without", "cannot"}


def load_cornell_reviews(csv_path: Path) -> str:
    archive = csv_path.with_suffix(".tar.gz")
    if not archive.exists():
        with urllib.request.urlopen(SOURCE_URL, timeout=60) as response:
            archive.write_bytes(response.read())
    raw = archive.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    rows = []
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as source:
        for label, extension in [("negative", "neg"), ("positive", "pos")]:
            member = next(
                item
                for item in source.getmembers()
                if item.name.endswith(f"rt-polarity.{extension}")
            )
            for line in source.extractfile(member).read().splitlines():
                rows.append({"label": label, "text": line.decode("cp1252", errors="replace")})
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return checksum


def spoken_text(text: str) -> str:
    text = re.sub(r"\s+([.!?,;:])", r"\1", text)
    return re.sub(r"\s+(['’](?:s|re|ve|ll|d|m|t)\b)", r"\1", text, flags=re.I)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", spoken_text(text).lower().replace("’", "'"))


def word_errors(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        current = [i]
        for j, observed in enumerate(hypothesis, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (expected != observed),
                )
            )
        previous = current
    return previous[-1]


def synthesize(text: str, target: Path, variant: int) -> None:
    text = spoken_text(text)
    if platform.system() == "Darwin":
        voice = ("Samantha", "Daniel")[variant]
        args = ["say", "-v", voice, "-r", ("170", "155")[variant], "-o", str(target), text]
        input_text = None
    else:
        engine = shutil.which("espeak-ng") or shutil.which("espeak")
        if not engine:
            raise RuntimeError("Установите espeak-ng для TTS.")
        args = [
            engine,
            "-v",
            ("en-us", "en-gb")[variant],
            "-s",
            ("170", "155")[variant],
            "-w",
            str(target),
            "--stdin",
        ]
        input_text = text
    subprocess.run(args, input=input_text, text=True, check=True, capture_output=True, timeout=60)
    if not target.is_file() or target.stat().st_size < 1000:
        raise RuntimeError(f"TTS не создал запись {target.name}.")


def negations(tokens):
    return [token for token in tokens if token in NEGATIONS or token.endswith("n't")]


def augment_train(train, validation, test, output: Path, *, per_class=40, seed=42, model="base"):
    from faster_whisper import WhisperModel

    output.mkdir(parents=True, exist_ok=True)
    audio_dir = output / "audio"
    audio_dir.mkdir(exist_ok=True)
    # Оба голоса и оба темпа есть в каждом классе.
    samples = []
    for _, group in train.groupby("label"):
        eligible = group.loc[group.text.map(lambda text: 7 <= len(words(text)) <= 24)]
        picked = eligible.sample(n=min(per_class, len(eligible)), random_state=seed)
        for i, row in enumerate(picked.itertuples(index=False)):
            samples.append((row, i % 2))
    split_keys = {tuple(words(text)) for text in pd.concat([train, validation, test]).text}
    variants = []
    manifest = []
    suffix = ".aiff" if platform.system() == "Darwin" else ".wav"
    signature = {
        "version": 1,
        "engine": platform.system(),
        "model": str(model),
        "samples": [row.id for row, _ in samples],
        "held_out": hashlib.sha256(
            "".join(sorted(pd.concat([validation, test]).id)).encode()
        ).hexdigest(),
    }
    cache = output / "augmented.csv"
    tag = output / "config.json"
    log = output / "manifest.csv"
    if (
        cache.is_file()
        and log.is_file()
        and tag.is_file()
        and json.loads(tag.read_text()) == signature
    ):
        return pd.read_csv(cache), pd.read_csv(log)

    def render(sample):
        row, variant = sample
        path = audio_dir / (row.id + suffix)
        synthesize(row.text, path, variant)
        return path

    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(render, samples))
    asr = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=4)
    for (row, variant), path in zip(samples, paths, strict=True):
        segments, _ = asr.transcribe(
            str(path), language="en", beam_size=1, vad_filter=True, condition_on_previous_text=False
        )
        transcript = " ".join(segment.text.strip() for segment in segments).strip()
        reference, recognized = words(row.text), words(transcript)
        mistakes = word_errors(reference, recognized)
        wer = mistakes / len(reference)
        key = tuple(recognized)
        if not key:
            reason = "empty"
        elif key in split_keys:
            reason = "duplicate"
        elif wer > 0.30:
            reason = "wer_above_0.30"
        elif negations(reference) != negations(recognized):
            reason = "negation_changed"
        else:
            reason = "accepted"
            variants.append({"text": transcript, "label": row.label, "id": row.id + "-tts"})
            split_keys.add(key)

        manifest.append(
            {
                "source_id": row.id,
                "label": row.label,
                "voice": variant,
                "audio": path.name,
                "reference_words": len(reference),
                "word_errors": mistakes,
                "wer": wer,
                "status": reason,
            }
        )
    augmentation = pd.DataFrame(variants, columns=["text", "label", "id"])
    audit = pd.DataFrame(manifest)
    augmentation.to_csv(cache, index=False)
    audit.to_csv(log, index=False)
    tag.write_text(json.dumps(signature))
    return augmentation, audit
