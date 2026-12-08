# Кейс 2. Тональность голосовых отзывов в Telegram

[Открыть ноутбук в Colab](https://colab.research.google.com/github/alekseybakin/netology-voice-sentiment/blob/main/classification.ipynb) · [Коммит с кодом и результатами эксперимента](https://github.com/alekseybakin/netology-voice-sentiment/commit/dcb2317e92feb1ad2e33e9477b664a2c27f7e1c2).

Отправьте боту англоязычный отзыв о фильме. В ответ он пришлёт расшифровку и тональность.

| Код | Класс |
| --- | --- |
| 0 | Негативная тональность |
| 1 | Позитивная тональность |

Материалы к домашним заданиям. [Карточка модели](model_card.md) · [Место модели в процессе](Model_BPMN.md) · [Проект автоматического переобучения](Model_retrain_BPMN.md).

## 1. Обучение и оценка

В ноутбуке сравниваю логистическую регрессию, TextCNN и BERT на коротких киноотзывах Rotten Tomatoes (Cornell Sentence Polarity Dataset v1.0, Pang и Lee, 2005). Там же собраны метрики, матрицы ошибок и примеры, на которых ошиблись модели. [Ноутбук](classification.ipynb). [Корпус и описание разметки](https://www.cs.cornell.edu/people/pabo/movie-review-data/).

В Colab выберите **Файл → Загрузить блокнот**, включите GPU и запустите все ячейки. Последняя ячейка сохраняет модель в `artifacts/best_model.zip`. Готовая модель для запуска сервера лежит в `artifacts/best_model`. [Google Colab](https://colab.research.google.com/).

### TTS-аугментация

Для озвучки взял по 40 отзывов каждого класса из train и использовал два голоса с разным темпом. Whisper расшифровал записи. Добавил в train только новые варианты с исходной меткой, WER до 30% и сохранёнными отрицаниями.

В сохранённом прогоне использовал синтезатор macOS. В Colab его заменяет eSpeak NG, поэтому число принятых вариантов может отличаться. Ноутбук сохраняет записи в `artifacts/tts/audio`. [Журнал сохранённого прогона](artifacts/tts/manifest.csv).

## 2. Окружение и проверка кода

Установите Python 3.12 и Poetry 2.2 или новее. Из корня репозитория выполните:

```bash
poetry env use python3.12
poetry sync
poetry run pre-commit install
poetry run pre-commit run --all-files
```

Poetry создаёт `.venv` рядом с `pyproject.toml` и устанавливает версии из `poetry.lock`. Git игнорирует само окружение и файлы `.env`. Для запуска сервиса без инструментов разработки используйте `poetry sync --only main`. Для локальных экспериментов или загрузки экспорта TextCNN/BERT добавьте экспериментальные зависимости командой `poetry sync --with train`.

Pre-commit запускает Ruff для проверки импорта, распространённых ошибок и формата Python-кода. Вручную форматирование можно применить командой `poetry run ruff format *.py`.

При первом вызове Faster Whisper скачивает модель `base`. Скрипт распознаёт речь в OGG/Opus, WAV и MP3.

```bash
poetry run python asr.py demo/positive.ogg --language en
```

## 3. Сервер и Telegram

Бот скачивает аудио из Telegram и отправляет его на `POST /classify`. Сервер распознаёт речь через Whisper, затем определяет тональность по тексту. Бот показывает расшифровку, код класса и пояснение. [Контракт HTTP](openapi.json).

В первом терминале запустите сервер Waitress с экспортированной моделью и случайным общим ключом.

```bash
export CASE_API_KEY="$(poetry run python -c 'import secrets; print(secrets.token_urlsafe(32))')"
poetry run python server.py
```

Во втором терминале задайте тот же `CASE_API_KEY` и токен бота, полученный у [@BotFather](https://t.me/BotFather). Команда `read` ниже рассчитана на zsh.

```bash
export CASE_API_KEY='вставьте значение из первого терминала'
read -rs 'TELEGRAM_BOT_TOKEN?Токен BotFather: '
export TELEGRAM_BOT_TOKEN
poetry run python bot.py
```

По умолчанию сервер слушает `127.0.0.1:8000`. Если бот запущен на другой машине, задайте `SERVER_URL` с HTTPS-адресом сервера за обратным прокси. Для загрузки другого экспорта задайте `MODEL_DIR`.

Отправьте боту `/start`, затем файлы из папки `demo`. Для `negative.ogg` бот должен вернуть `0`, для `positive.ogg` – `1`.

### Локальная демонстрация

```bash
poetry run python verify_demo.py
```

Скрипт подаёт два аудиофайла обработчику бота и показывает ответы в терминале. Бот отправляет файлы на локальный сервер по HTTP. Для этой проверки токен Telegram не нужен. [Видео локального прогона](demo/demonstration.mp4).

## Результаты сохранённого прогона

| Модель | Macro-F1, val | Accuracy, test | Macro-F1, test | Weighted-F1, test | PR-AUC, test | ROC-AUC, test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + логистическая регрессия | 0,7661 | 0,7538 | 0,7537 | 0,7537 | 0,8526 | 0,8464 |
| TextCNN | 0,7247 | 0,7388 | 0,7385 | 0,7385 | 0,8138 | 0,8120 |
| BERT | 0,7491 | 0,7494 | 0,7492 | 0,7492 | 0,8463 | 0,8326 |

Для сервера выбрана модель с наибольшим macro-F1 на валидации: TF-IDF + логистическая регрессия. Там же выбраны learning rate и лучшие эпохи TextCNN и BERT. [Перебор настроек](artifacts/neural_search.csv).

Из 80 озвученных тренировочных отзывов добавлено 43 расшифровки. При тех же настройках логистической регрессии macro-F1 на валидации выросла с 0,7623 до 0,7661. [Матрицы ошибок](artifacts/confusion_matrices.png) · [Точные значения метрик](artifacts/test_metrics.csv).
