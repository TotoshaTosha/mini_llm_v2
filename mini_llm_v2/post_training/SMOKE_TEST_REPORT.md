# SMOKE_TEST_REPORT.md — техническая проверка SFT + DPO (LoRA) на Qwen2.5-0.5B-Instruct

Дата: 24 декабря. Статус: **ГЕЙТ ПРОЙДЕН — 14/14 проверок PASS, exit 0.**
Проект готов к подготовке датасетов и полноценному обучению (с условиями — см. п. 10).

Артефакты: `logs/smoke/smoke_log.txt`, `logs/smoke/smoke_results.json`,
`logs/smoke/diag_log.txt` / `diag2_log.txt` (+ `*_results.json`),
`logs/smoke/precompute_timing.json`, `checkpoints/dpo_smoke/` (DPO-адаптер, 44.5 MiB).

---

## 1. Состояние окружения

- Отдельное venv: `mini_llm_v2/post_training/.venv`, создано с
  `--system-site-packages` (переиспользует PyTorch предобучения). Проверено:
  transformers импортируется из venv, torch — из системного окружения.
- `HF_HOME=E:/ai_project/.hf_cache` — задаётся в каждом скрипте **до** импортов
  `huggingface_hub`/`transformers`; фактический кэш лежит на E: (не на C:).
- Гейт `check_env.py`: пройден (11/11 OK) — диск E: 190 GiB, CUDA доступна,
  VRAM свободно 6.96 GiB, версии стека подтверждены, экспорты TRL на месте.
- Системное окружение предобучения не изменялось: `logs/env/system_freeze_before/after`
  идентичны (сняты предыдущей сессией, повторно не трогались).
- Диск после очистки temp-каталогов: C: 17.3 GiB свободно, E: 190 GiB.

## 2. Установленные версии (проверено импортом в venv, не по freeze)

| Пакет | Версия | Источник |
|---|---|---|
| Python | 3.13.7 | venv (system-site) |
| torch | 2.6.0+cu124 | унаследован из окружения предобучения |
| transformers | 5.27.1 | venv |
| trl | 1.20.0 | venv |
| peft | 0.22.0 | venv |
| datasets | 5.2.0 | venv |
| accelerate | 1.16.0 | venv |
| huggingface_hub | 2.8.0 | venv |
| safetensors | 0.8.0 | venv |
| tokenizers | 0.23.3 | venv |

## 3. Загруженная модель

- `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae557604adf67be50417f59c2c2f167def9a775`
  (зафиксирован в `checkpoints/base/meta.json`, sha256 по каждому файлу).
- `model.safetensors` 988 097 824 байт, 494 032 768 параметров, загрузка в fp16.
- Chat template присутствует; контрольная генерация конечна (проверено
  предыдущей сессией в `model_check.json` и переподтверждено загрузкой в smoke).
- Снапшот лежит в кэше на E:; исходная Qwen нигде не перезаписывалась.

## 4. Результаты SFT smoke test (2 шага)

Конфигурация: LoRA `r=16, alpha=32, dropout=0.05`, target
`q/k/v/o/gate/up/down_proj`; `SFTConfig(fp16=True, max_length=256,
assistant_only_loss=True, packing=False, batch=2, max_steps=2, lr=1e-4)`.

| Проверка | Результат |
|---|---|
| Маскирование labels (`assistant_only_loss`) | PASS: в лоссе только `'Hello!<|im_end|>\n4.<|im_end|>\n'`; системные/пользовательские части → `-100` |
| Стоп-токен `<|im_end|>` внутри лосса | PASS (модель учится останавливаться) |
| 2 шага forward/backward | PASS: loss `2.175 → 1.089`, градиенты конечны |
| Изменение обучаемых параметров | PASS: все 336 тензоров адаптера изменились |
| Шаги применены (не пропущены GradScaler) | PASS: 2/2, scale остался 1024 (ни одного inf-шага) |

Итог этапа SFT: 14.9 с, пик VRAM 2.068 GiB.

## 5. Сохранение и объединение адаптера

| Проверка | Результат |
|---|---|
| Сохранение адаптера | PASS: 44.5 MiB (`adapter_config.json` + `adapter_model.safetensors`) |
| Повторная загрузка адаптера | PASS: 8 798 208 trainable-параметров (0.494B base + 8.8M LoRA ≈ 1.8% параметров) |
| `merge_and_unload()` | PASS: merged-модель сохранена, 942.3 MiB |
| Повторная загрузка merged-SFT | PASS: загружена с диска в DPO-этапе; probe-forward воспроизведён |

Численное подтверждение корректности merge: `max|logits(disable_adapter) −
logits(merged SFT)| = 0.0` — отключённый DPO-адаптер даёт **побитово те же**
logits, что и объединённая SFT-модель.

## 6. Результаты DPO smoke test (2 шага)

Конфигурация: merged-SFT как base, новый LoRA через `peft_config`,
`ref_model=None`, `beta=0.1`, `loss_type="sigmoid"`, `max_length=256` (в smoke;
в плане 512), `precompute_ref_log_probs=True`, `fp16=True`.

| Проверка | Результат |
|---|---|
| `ref_model=None` принят (PEFT-путь) | PASS: отдельная reference-модель не создаётся, одна копия весов в VRAM |
| `precompute_ref_log_probs` | PASS: колонки `ref_chosen_logps`/`ref_rejected_logps` в датасете до train() |
| Reference-логиты конечны | PASS: `[-33.644, -26.458, -30.517, -30.023]` |
| Reference == merged-SFT (численно) | PASS: diff = 0.0 (< 1e-3) — reference действительно merged-SFT, не instruct |
| 2 шага DPO | PASS: loss `0.6931 → 0.6599`, адаптер изменился, градиенты конечны |
| Шаги применены (не пропущены GradScaler) | PASS: 2/2, scale остался 1024 |
| Политика отошла от reference | PASS: `max|logits(policy) − logits(ref)| = 1.09` после 2 шагов |
| Поведение предпочтений | `rewards/accuracies`: 0 → 1.0; `rewards/margins`: 0 → 0.068 |

Начальный loss `ln(2) = 0.6931` на шаге 1 — ожидаемо: LoRA-инициализация даёт
`lora_B = 0`, политика == reference; после первого применённого шага политика
меняется. DPO-адаптер сохранён в `checkpoints/dpo_smoke/` (44.5 MiB, вне git).

## 7. Время выполнения операций

| Операция | Время |
|---|---|
| Загрузка instruct-модели fp16 (из кэша) | ~1.2 с (предыдущее измерение: 7.8 с) |
| SFT: 2 шага обучения (`train_runtime`) | 2.7 с (~1.36 шаг/с) |
| Этап SFT целиком (загрузка×2, обучение, merge, save merged) | 14.9 с |
| DPOTrainer init (включая precompute_ref_log_probs на 4 парах) | 8.4 с |
| Precompute ref-логитов, чистое время | **0.76 с за 4 пары (381 мс/батч из 2 пар)** |
| DPO: 2 шага обучения (`train_runtime`) | 2.0 с (~1.0 шаг/с) |
| Этап DPO целиком | 13.1 с |
| Весь smoke (SFT + DPO + сохранения) | 28.1 с |
| Ref-forward одной короткой последовательности (контекст) | 104 мс |

**Важно (замер, не оценка):** precompute_ref_log_probs на smoke-данных занимает
доли секунды, но масштабируется линейно по парам и длине последовательностей.
Для 1–2k пар при `max_length=512` это заведомо **минуты (порядка десятков
минут), а не «несколько секунд»**, как предполагалось в PLAN.md. Точный замер
будет сделан на этапе подготовки DPO-данных; выгода `ref_model=None` (одна
копия весов в VRAM) сохраняется.

## 8. Пиковое потребление VRAM

| Этап | Пик VRAM |
|---|---|
| Загрузка instruct fp16 + генерация (пред. сессия) | 0.939 GiB |
| SFT smoke (batch 2, seq 256, LoRA, grad ckpt) | 2.068 GiB |
| DPO smoke (тот же масштаб) | 2.272 GiB |
| **Максимум за smoke** | **2.272 GiB из 8 GiB** |

Запас большой: реальное обучение (batch 2, seq 512) оценочно уложится в ~3–4.5
GiB (измерить на шаге 5 плана). Для справки: вариант «веса fp32 + fp32-compute»
требовал 2.96 GiB на том же масштабе (см. п. 9.3).

## 9. Обнаруженные проблемы и решения

### 9.1 ГЛАВНАЯ: GradScaler пропускал все шаги оптимизатора (первый прогон: 10/11, check 6 FAIL)

Симптомы: DPO-адаптер не менялся (`changed=False`), loss застревал на `ln(2)`,
`grad_norm: nan` в логах SFT и DPO, post-train проверка градиентов «проходила».

Диагностика (скрипты `diag_dpo.py`, `diag_dpo2.py`):

- Адаптер **в графе вычислений** (TEST A: случайный `lora_B` меняет logits на 14.7) — не обход LoRA.
- `found_inf=1.0` на каждом шаге при scale 65536 и 32768; `was_skipped=True`; параметры не менялись.
- Причина: при `fp16` цепочка активационных градиентов в backward содержит значения, которые
  при умножении на scale 65536 превышают максимум fp16 (65504) → inf → `found_inf` →
  `scaler.step` пропускает обновление. За 2 шага scale не успевает адаптироваться
  (нужно ~4–6 уменьшений вдвое: дефолтный scaler восстановился только к шагу 4 из 10).
- fp32-веса **не** лечат: активационные градиенты при autocast остаются fp16 (проверено).
- Пост-проверка `grads_finite` после `train()` была вакуумно истинной: `model.zero_grad()`
  вызывается **после** `optimizer.step()`, все `p.grad = None`.

Решение: `init_scale=1024` (запас ~8× над измеренными немасштабированными
градиентами ≤ 8 для DPO и ≤ 55 в CE-экстремуме; 55×1024 = 56 320 < 65 504).
Защита GradScaler от inf/nan-шагов сохранена. После фикса — 14/14 PASS.

### 9.2 Ненадёжные проверки в smoke-скрипте

- Проверка градиентов перенесена в колбэк `StepDiag.on_pre_optimizer_step`
  (до `zero_grad`); добавлен подсчёт применённых/пропущенных шагов через
  `accelerator.optimizer_step_was_skipped` — теперь пропуск шагов невозможен незаметно.
- Добавлена отсутствовавшая проверка изменения обучаемых параметров для SFT (п. 5 задания).

### 9.3 ВыборPrecision-стратегии (зафиксирован)

Сравнены три варианта (diag2): дефолтный scaler (первые шаги пропадают, но
восстанавливается), scaler отключён (детерминированно, 1.03 с/шаг), полный
fp32-compute (1.07 с/шаг, VRAM 2.92 GiB). Выбран вариант «fp16 + autocast +
GradScaler(init_scale=1024)»: быстрый, детерминированный на старте, с защитой
от inf/nan-шагов. **Требование: перенести `use_stable_scaler()` в
`train_sft.py` и `train_dpo.py`** (сейчас — только в smoke).

### 9.4 API TRL 1.20.0: нет `max_prompt_length`

`DPOConfig` в trl 1.20.0 не содержит `max_prompt_length` (удалён из API;
подтверждено по `dataclasses.fields`). Усечение контролируется `max_length` +
`truncation_mode` (по умолчанию `keep_start`). Решение о политике усечения
длинных промптов orca — принять на этапе подготовки DPO-данных.
`loss_type="sigmoid"` валиден (в TRL 1.20 это список; строка автоматически
заворачивается в `["sigmoid"]`).

### 9.5 Мелкие замечания

- Warning PEFT «base_model_name_or_path renamed» при загрузке merged-модели из
  локального пути — косметический, ожидаем для локального чекпоинта.
- Warning «unauthenticated requests to HF Hub» — модель уже в кэше, влияния нет.
- `FutureWarning`: `gradient_checkpointing` → `activation_checkpointing` (переименование
  в transformers 6; сейчас работает).
- Temp-каталоги прошлых прогонов (~2 ГБ на C:, включая две merged-модели по 987 МБ,
  и 2.2 ГБ на E:) удалены; скрипты запускать с `TMPDIR=E:/ai_project/.tmp_smoke`.

## 10. Вывод: готовность к полноценному обучению

**ПРОЕКТ ГОТОВ к подготовке датасетов (ultrachat_200k SFT, orca_dpo_pairs DPO)
и полноценному обучению.** Технически подтверждено на стеке
transformers 5.27.1 / trl 1.20.0 / peft 0.22.0 / torch 2.6.0+cu124 (RTX 2070 SUPER):

1. SFT с LoRA и `assistant_only_loss=True` обучает реально (параметры меняются, лосс падает).
2. `merge_and_unload()` корректен: reference DPO численно == merged-SFT (diff 0.0).
3. DPO с `ref_model=None` + `precompute_ref_log_probs=True` работает, reference-путь верный.
4. VRAM 2.27 GiB из 8 GiB на smoke-масштабе — запас для batch 2 × seq 512.

Условия для шагов 5 и 9 плана (обучение):

- перенести `use_stable_scaler()` (init scale 1024) в `train_sft.py`/`train_dpo.py`
  и логировать `grad_norm`/scale — иначе первые ~4 шага каждого прогона будут
  молча пропадать;
- заложить бюджет времени на precompute ref-логитов (замер на этапе подготовки данных);
- решить политику усечения промптов (вместо удалённого `max_prompt_length`).

Полноценное обучение не запускалось — жду подтверждения.

---

## Приложение. Отчёт по Git

- Ветка: `master`. Исходное состояние: 1 коммит `e862369` (состояние до SFT/DPO),
  рабочее дерево чистое, незакоммиченных изменений не было.
- Коммиты этой сессии (в порядке создания):
  1. `5c70a91` — `test: add GradScaler fp16 diagnostics for smoke DPO`
     (diag_dpo.py, diag_dpo2.py + логи/результаты диагностики);
  2. `a802113` — `fix: stabilize smoke test GradScaler and verify optimizer steps apply`
     (smoke_test.py, measure_precompute.py + логи/результаты smoke и замера precompute);
  3. `39981f8` — `chore: keep post-training checkpoints on disk, out of git`
     (дополнение .gitignore);
  4. текущий — `docs: add SFT/DPO smoke test report` (этот файл).
- Намеренно НЕ добавлены в Git:
  - `post_training/checkpoints/dpo_smoke/` — бинарные веса адаптера (44.5 MiB),
    воспроизводимы smoke-скриптом; теперь исключены .gitignore'ом;
  - временные каталоги (tempfile) — удалены после прогонов;
  - ранее существовавшие тяжёлые файлы не трогались.
- Незакоммиченные изменения после всех коммитов: отсутствуют.

**Открытый вопрос к владельцу проекта (не решался самостоятельно):** в коммит
`e862369` (прошлая сессия) попали `model.safetensors` HF-кэша (988 МБ) и корпус
`data/processed/train.txt` (154 МБ) — паттерн `ai_project/.hf_cache/` в
`.gitignore` не срабатывает (репозиторий и есть `E:/ai_project`; нужен паттерн
`.hf_cache/`). История не переписывалась. Возможный безопасный фикс без
переписывания истории: исправить `.gitignore` + `git rm -r --cached .hf_cache`
(файлы останутся на диске) + отдельный коммит; объём `.git` (~1 ГБ) при этом
не уменьшится — для этого потребовался бы rewrite истории (только по вашему
решению).
