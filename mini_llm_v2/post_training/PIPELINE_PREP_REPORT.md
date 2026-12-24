# PIPELINE_PREP_REPORT.md — подготовка SFT/DPO pipeline, датасетов и модели 60M

Дата: 24–25 декабря. Статус: **инфраструктура готова и проверена короткими
прогонами; полноценные обучения НЕ запускались (требуют подтверждения).**

---

## Часть A. SFT/DPO

### A.1. Состояние окружения и версии

Окружение `post_training/.venv` не менялось (проверено в smoke-этапе):
Python 3.13.7, torch 2.6.0+cu124, transformers 5.27.1, trl 1.20.0, peft 0.22.0,
datasets 5.2.0, accelerate 1.16.0, huggingface_hub 2.8.0. `HF_HOME=E:/ai_project/.hf_cache`.

### A.2. Подготовленные датасеты

| Датасет | Источник | Лицензия | train | val | seed |
|---|---|---|---:|---:|---|
| SFT | `HuggingFaceH4/ultrachat_200k` / `train_sft` (streaming) | MIT | 2850 | 150 | 1234 |
| DPO | `Intel/orca_dpo_pairs` / `train` (12 859 строк) | Apache-2.0 | 1395 | 105 | 1234 |

Параметры подготовки (зафиксированы в `stats.json` каждого датасета):

- **SFT** (`configs/prepare_sft.yaml`): цель 3000 диалогов; фильтры — max 6 пар
  user+assistant (исключено 46), max 12000 символов (исключено 100), дедуп по
  хешу всех сообщений (0 дублеров на потоке 3147), split по prompt_id —
  пересечений нет (assert в скрипте + независимая проверка в check_datasets.py).
- **DPO** (`configs/prepare_dpo.yaml`): цель 1500 пар; фильтры — JSON-ответы (2),
  ответ > 224 ток. Qwen (1419 — главный канал отсева: orca-ответы длинные),
  дубли промптов (38), промпт > 256 ток. (0). Split без пересечений (assert).

Файлы: `post_training/data/{sft,dpo}/{train,val}.jsonl` + `stats.json`
(на диске, вне git; регенерируются скриптами с фиксированным seed).

### A.3. Проверки датасетов (`check_datasets.py` — 11/11 PASS)

- Схема и валидность всех примеров обоих датасетов.
- Отсутствие пересечений train/val (SFT и DPO).
- Отсутствие пустых/некорректных примеров, chosen != rejected.
- **assistant_only_loss через TRL**: лосс только на ответах ассистента
  (0 проблемных из 10 выборочных диалогов). Важное наблюдение: сырой
  `apply_chat_template` у Qwen возвращает **нулевую** assistant-маску (в шаблоне
  нет `{% generation %}`) — TRL сам подставляет training-шаблон; проверка
  построена через SFTTrainer, не через сырой шаблон.
- Гарантия укладки DPO-пар в max_length=512 (усечение TRL не срабатывает).

### A.4. Перенос GradScaler-стратегии (`posttrain_utils.py`)

- `use_stable_scaler()`: патч **существующего** scaler Accelerate
  (`scaler._init_scale = 1024`), второго GradScaler нет; assert в train-скриптах
  гарантирует фактическое применение (`patched=True` проверено в обоих прогонах).
- `StepDiag`: логирует per-step JSONL (`step`, `skipped`, `scale`, `grads_finite`),
  считает применённые/пропущенные шаги через
  `accelerator.optimizer_step_was_skipped`, проверяет градиенты до zero_grad,
  печатает предупреждение при каждом пропуске. Сводка попадает в run_summary.json.
- Логирование scale: в JSONL каждого шага и в итоговой сводке.

### A.5. Тренировочные скрипты — короткие проверки

**`train_sft.py`** (конфиг `configs/train_sft.yaml`): прогон 8 шагов + resume до 10.

| Метрика | Значение |
|---|---|
| VRAM пик (seq 1024, batch 2×accum 8) | 3.11 GiB |
| Время шага | 9.27 с → 500 шагов ≈ **77 мин** (+eval ~25 с × 5) |
| Шаги | 8/8 применены, 0 пропущено, scale 1024 стабилен |
| loss / grad | train 1.27, eval 1.334; градиенты конечны (336 тензоров/шаг) |
| resume | работает (продолжение с checkpoint-8 до 10) |
| checkpoint | adapter (44.5 MiB) + checkpoint-8 + trainer_state.json |

**`merge_sft.py`**: merge_and_unload 3–4 с, forward конечен, сохранение в
`checkpoints/sft_merged/` (942 MiB) + `merge_meta.json` (sha256 адаптера и весов).
Исправление по ходу: **токенизатор сохраняется вместе с моделью** (без него DPO
не может загрузить chat template).

**`train_dpo.py`** (конфиг `configs/train_dpo.yaml`): прогон 6 шагов.

| Метрика | Значение |
|---|---|
| VRAM пик | 3.13 GiB |
| reference == merged-SFT | max diff 0.0 (assert < 1e-3 встроен в скрипт) |
| precompute_ref_log_probs | колонки создаются в __init__; чистый замер: 100 пар → 16.7 с init; **1395 пар ≈ 4 мин** (линейно) |
| Шаги | 6/6 применены, 0 пропущено, scale 1024 стабилен |
| eval после 6 шагов | rewards/accuracies 1.0, margins 0.909, eval_loss 0.38 |
| checkpoint | adapter + checkpoint-6 + step_diag.jsonl |

Время шага DPO ~52 с при accum 8 (в прогоне смешаны train+eval); полный прогон
300 шагов оценочно **2.5–4 ч** — уточнить на реальном запуске.

### A.6. Политика усечения DPO (вместо max_prompt_length)

В TRL 1.20.0 `DPOConfig` не имеет `max_prompt_length` (проверено по
dataclasses.fields). Усечение TRL работает на уровне токенов коллатора
(`max_length` + `truncation_mode`, дефолт keep_start — режет хвост ответа).
Выбранная политика: **фильтрация вместо молчаливого усечения**:
- conversational-формат: prompt = [system (если непустой), user(question)],
  chosen/rejected = [{role: assistant, content: ...}] (требование TRL 1.20 —
  в conversational-ветке completion должен быть списком сообщений);
- примеры с промптом > 256 ток. Qwen или ответом > 224 ток. **исключаются**
  и counted в stats (`too_long_prompt` / `too_long_completion`);
- отобранные пары гарантированно влезают в max_length=512 — усечение TRL не
  срабатывает вовсе (проверено на 250 парах), системные инструкции не режутся.
- Ограничение: политика исключила 1419/12 859 пар (11%) — mostly длинные
  ответы; для полного orca можно поднять лимиты, но тогда потребуется
  max_length>512 и пересмотр VRAM.

### A.7. Оценка post-training (`evaluate.py` + `eval_prompts.json`)

26 промптов, 5 категорий (format_list/sentence/json/start, simple_facts,
multi_step, ambiguous, missing_info). Для каждого состояния (instruct/sft/dpo):
greedy + 1 сэмпл (temp 0.7, top_p 0.9, seed 1234), все ответы в jsonl;
метрики: format compliance по 10 регэксп-проверкам, доля повторных 4-грамм,
средняя длина. Все три состояния прогнаны (инфраструктура работает).

**Ограничение интерпретации**: текущие адаптеры от коротких тестов (8 шагов SFT,
6 шагов DPO) — числа не характеризуют обучение. Held-out preference-метрики
(eval_dataset DPO) готовы в train_dpo.py. После полноценного обучения:
сравнение трёх состояний на одинаковых промптах; DPO-эффект оценивается
по preference-метрикам на отложенных парах, а не только по format compliance.

### A.8. Проблемы и ограничения (найденные в этой части)

1. **91% диалогов ultrachat длиннее 512 токенов** (медиана 1047, p95 1975):
   при max_length=512 keep_start-усечение оставляло бы начало ответа без
   стоп-токена у большинства примеров → `max_length=1024` в конфиге SFT
   (~20% примеров всё ещё усекаются — ограничение зафиксировано).
2. Conversational-DPO в TRL 1.20 требует chosen/rejected **списками сообщений** —
   строки падают в tokenize_fn (TypeError); исправлено в prepare_dpo_data.py.
3. merge_sft.py: без сохранения токенизатора DPO падает на chat template —
   исправлено.
4. `eval_strategy="steps"` у SFTTrainer оценивает на val (150 диалогов ~25 с) —
   в бюджет полного прогона включено.
5. Streaming-датасеты: revision не зафиксирован (parquet-снапшот источника может
   меняться) — зафиксированы seed и параметры фильтрации; для строгой
   воспроизводимости можно кешировать исходные файлы на диск (не делалось).

---

## Часть B. Модель 60M

### B.1. Конфигурация и точное число параметров

`configs/scaling_model_xlarge_60m.yaml`: d_model 640, 12 слоёв, 10 голов,
2 KV-головы (head_dim 64), FFN hidden 1856 (ffn_mult **2.9**), vocab 8192,
tie_embeddings, контекст 256.

| Величина | Значение |
|---|---|
| Всего параметров | **59,817,600** (59.82M ≤ 60M, подобрано снизу) |
| Без embedding | 54,574,720 |
| GQA-делимость | 10 % 2 == 0 ✓ |
| head_dim чётный (RoPE) | 64 ✓ |
| Проверка фактом | инстанцирование TransformerLM, forward, checkpoint round-trip |

Почему ffn_mult 2.9: при стандартном 8/3 (как у всей серии) получается 56.87M;
2.9 подобран расчётом под лимит 60M снизу. Отличие зафиксировано в комментарии
конфига. Условия протокола идентичны серии (см. `configs/scaling_xlarge_60m.yaml`).

### B.2. Локальный benchmark (RTX 2070 SUPER, fp32, протоколный batch 32×256)

| Метрика | Значение |
|---|---|
| Время шага | **8.63 с** (10 замеров после прогрева) |
| VRAM пик | **6.82 GiB из 8** |
| loss / grad_norm | конечны (стартовое поведение как у других точек) |
| checkpoint round-trip | ok, 111 тензоров, 228 MiB |
| Прогноз 2000 шагов | **288 мин ≈ 4.8 ч** (без eval; +eval ~4 мин) |

### B.3. Решение: локально или Kaggle

**Рекомендация — Kaggle 2×T4.** Локально технически возможно (~4.8 ч), но:
VRAM 6.82/8 GiB — запас 15% при известной desktop-нагрузке на GPU (помехи
замерам фиксировались в аудите); один прогон занимает почти половину ночи,
а для scaling-эксперимента могут понадобиться повторные запуски. На 2×T4
(per-GPU 16, эффективный batch 32, DDP) ожидаемо ~1.5–2.5 ч на прогон.
Локальный полный запуск **не начинался** — по правилам задания требует
отдельного подтверждения; если хочется локально — оценка выше, VRAM впритык.

### B.4. Подготовка Kaggle-переноса (готово к запуску)

- `post_training/kaggle/train_ddp.py`: DDP-тренер, **протокол сохранён**
  (per-GPU 16 × 2 GPU = эффективный 32; DistributedSampler по seed 1234);
  checkpoint-формат совпадает с src/train.py (совместимость resume/анализа);
  бэкенд nccl на Linux, gloo-fallback (локальная сборка torch под Windows NCCL
  не содержит — проверено `is_nccl_available()==False`); rank 0 пишет
  checkpoint + `ddp_summary.json` (loss/grad finite, VRAM, с/шаг).
- `kaggle_60m_orchestrator.ipynb`: git → зависимости → **фактическая** проверка
  GPU (не предполагает 2×T4; корректен и на 1 GPU) → подключение данных →
  distributed smoke (6 шагов) с гейтом → полный прогон только за явным
  `RUN_FULL=True` → выгрузка артефактов через Save Version.
- `DATA_README.md`: как собрать и загрузить мини-датасет (train_ids/val_ids/
  tokenizer, ~74 МБ).
- Локальная проверка DDP-пути: world=1, gloo+CUDA — loss 9.14→7.87 конечен,
  checkpoint round-trip `All keys matched successfully`. Прямой torchrun-TCP на
  Windows блокируется firewall'ом (известно); на Kaggle Linux — работает.
  Полный 2×T4-прогон на Kaggle не выполнялся (нет доступа из этой сессии) —
  notebook готов, фактический запуск требует вашей сессии Kaggle.

---

## Часть C. Воспроизводимость

### C.1. Новые файлы

```
post_training/
  scripts/ prepare_sft_data.py  prepare_dpo_data.py  check_datasets.py
           posttrain_utils.py   train_sft.py  merge_sft.py  train_dpo.py  evaluate.py
  configs/ prepare_sft.yaml  prepare_dpo.yaml  train_sft.yaml  train_dpo.yaml
           eval_prompts.json
  kaggle/  train_ddp.py  kaggle_60m_orchestrator.ipynb  DATA_README.md
configs/  scaling_model_xlarge_60m.yaml  scaling_xlarge_60m.yaml  CORPUS_LANGUAGE.md
(на диске, вне git)  data/{sft,dpo}/  runs/{sft_full,dpo_full}/  logs/eval/  checkpoints/sft_merged/
```

### C.2. Git

Ветка `master`, исходное состояние — чистое дерево на `d44635d`. Коммиты этой
части: `83bcea4` (конфиг 60M), `b6a044d` (SFT/DPO pipeline + датасеты +
оценка), `c408cc7` (benchmark/DDP/Kaggle + языковая фиксация корпуса), текущий
документ. Незакоммиченных изменений нет; веса/данные/кэши в git не попадали
(.gitignore дополнен: `post_training/{data,runs}`, `logs/eval`).

### C.3. Инструкции запуска (полные прогоны)

```bash
# SFT (~77 мин): из mini_llm_v2/
post_training/.venv/Scripts/python post_training/scripts/train_sft.py --config post_training/configs/train_sft.yaml
# merge:
post_training/.venv/Scripts/python post_training/scripts/merge_sft.py
# DPO (~2.5-4 ч + 4 мин precompute):
post_training/.venv/Scripts/python post_training/scripts/train_dpo.py --config post_training/configs/train_dpo.yaml
# оценка трёх состояний:
post_training/.venv/Scripts/python post_training/scripts/evaluate.py --states instruct sft dpo
# 60M на Kaggle: залить мини-датасет (DATA_README.md), открыть notebook, выполнить шаги 1-6, гейт, затем RUN_FULL=True
# 60M локально (если подтверждено): python src/train.py --config configs/scaling_xlarge_60m.yaml
```

### C.4. Незавершённые задачи (ожидают подтверждения/решения)

1. **Полное SFT** 500 шагов — конфиг и скрипт готовы, не запущено.
2. **merge + полное DPO** 300 шагов — после SFT.
3. **Полный прогон 60M** — выбор: Kaggle 2×T4 (рекомендую) или локально (~4.8 ч, VRAM впритык).
4. Held-out preference-оценка DPO и side-by-side сравнение — после реальных обучений.
5. Открытый вопрос прошлой сессии: тяжёлые файлы (HF-кэш 988 МБ, train.txt 154 МБ)
   в коммите `e862369` — паттерн `.gitignore` не покрывает `.hf_cache/` в корне
   репозитория; нужен `git rm -r --cached .hf_cache` + фикс паттерна (историю не
   переписывал без вашего решения). Датасетные кэши этой сессии попали в
   untracked `.hf_cache/datasets/` и пока не коммитились.
6. Русскоязычный корпус — отдельная будущая задача (зафиксировано в
   CORPUS_LANGUAGE.md, к текущей серии не примешивается).
