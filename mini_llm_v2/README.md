# mini_llm_v2 — маленькая LLM с нуля (stage 1)

Модульная реализация для темы 10: BPE-токенизатор (HF `tokenizers`) +
декодерный трансформер с нуля (RMSNorm, RoPE, GQA, SwiGLU) + обучение +
validation loss + checkpoint + генерация.

Старый проект (`src/`, `data/`, `logs/` в корне репозитория) не используется
и не модифицируется.

## Структура

```
mini_llm_v2/
├── configs/
│   ├── model_small.yaml        # архитектура трансформера
│   └── train_small.yaml        # гиперпараметры запуска обучения
├── data/
│   ├── raw/                    # исходные данные КАК СКАЧАНЫ (+ DATA_SOURCE.md: источник, лицензия)
│   └── processed/              # train.txt / val.txt / stats.json / tokenizer/ / *_ids.npy / tokenizer_stats.json
├── scripts/
│   ├── download_corpus.py      # скачивание исходного корпуса (Range-запрос, префикс 160 МБ)
│   ├── prepare_corpus.py       # фильтрация, дедупликация, split train/val, статистика
│   └── train_tokenizer.py      # обучение BPE на train, проверка round-trip, претокенизация в .npy
├── src/
│   ├── tokenizer.py            # обёртка HF tokenizers: ByteLevel BPE, загрузка/сохранение
│   ├── model.py                # трансформер с нуля: RMSNorm, RoPE, GQA, SwiGLU, causal mask
│   ├── data.py                 # PackedTokenDataset: окна потока токенов, targets = сдвиг на 1
│   ├── train.py                # цикл обучения: AdamW, warmup+cosine, grad clip, CSV-лог, checkpoint, resume
│   └── generate.py             # загрузка checkpoint, greedy/sampling, temperature, top-k
├── tests/
│   └── test_pipeline.py        # все проверки пайплайна одним прогоном
├── checkpoints/                # (v2) чекпоинты обучения
└── logs/                       # (v2) CSV метрик и примеры генерации
```

## Корпус

- Источник: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
  (Eldan & Li, 2023, «TinyStories: How Small Can Language Models Be and Still
  Speak Coherent English?», arXiv:2305.07759).
- Лицензия: **CDLA-Sharing-1.0** (разрешает использование и распространение с указанием источника).
- Скачивается префикс 160 МБ файла `TinyStories-train.txt` (~175k историй) —
  достаточно для stage 1 и экономит время/диск (полный файл ~1.9 ГБ).
- Исходник хранится нетронутым в `data/raw/`; вся обработка пишется в `data/processed/`.

## Команды (из каталога `mini_llm_v2/`)

```bash
# 1) зависимости (токенизаторы уже стоят: tokenizers 0.23.3)
pip install -r requirements.txt

# 2) корпус: скачать -> очистить/дедуп/split -> статистика
python scripts/download_corpus.py
python scripts/prepare_corpus.py

# 3) BPE-токенизатор (только на train!) + претокенизация в uint16 .npy
python scripts/train_tokenizer.py

# 4) проверки всего пайплайна
python tests/test_pipeline.py

# 5) обучение
python src/train.py --config configs/train_small.yaml
#   продолжить: python src/train.py --config configs/train_small.yaml --resume checkpoints/small_v1/checkpoint.pt

# 6) генерация из checkpoint
python src/generate.py --checkpoint checkpoints/small_v1/checkpoint.pt --mode sample \
    --temperature 0.8 --top-k 50 --num-samples 4 --prompt "One day, a little girl named Lily"
```

Все пути в конфигах — относительно каталога `mini_llm_v2/`.

## Фактические результаты stage 1 (прогон 23.12)

| Показатель | Значение |
|---|---|
| Корпус | 173,167 уникальных историй (после фильтров и дедуп); train 171,435 / val 1,732 |
| Токенизатор | ByteLevel BPE, vocab 8192, round-trip 30/30 точный, UNK rate = 0 |
| Поток токенов | train 36.5M / val 368k |
| Параметры модели | **12,587,904** всего (9,442,176 без embedding) |
| Обучение | 2000 шагов, batch 32, seq 256, 16.4M токенов, 376 c на RTX 2070 SUPER |
| Train loss | 8.53 (шаг 20) -> **2.29** (шаг 2000) |
| Val loss | **2.3347** (ppl 10.33) |
| Проверки | tests/test_pipeline.py — 10/10 PASS |
| Генерация | связный текст в стиле TinyStories (см. logs/generation_small_v1.txt) |

Найденные и исправленные при прогоне баги: (1) tokenizers 1.0.0 удалил
`trainers` — откат на 0.23.3; (2) broadcast-ошибка в apply_rope (ширина таблиц
cos/sin vs половинки вектора); (3) отсутствовал repeat_interleave KV-голов в GQA.

## Заметки по архитектуре

- RMSNorm (pre-norm), RoPE, GQA (n_kv_heads < n_heads), SwiGLU FFN, weight tying
  embedding/lm_head, явная каузальная маска через `scaled_dot_product_attention`.
- KV-cache для инференса — следующий этап (сейчас генерация пересчитывает контекст,
  для маленькой модели и коротких текстов это быстро и корректно).
- Распределённое обучение, scaling laws, SFT/DPO — последующие этапы.
