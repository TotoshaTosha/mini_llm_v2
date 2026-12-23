# PLAN.md — Post-training (SFT + DPO с LoRA): план + техническая проверка реализуемости

Статус: **план согласован с правками (23 декабря), техническая проверка API проведена
по исходникам выбранных версий; обучение не запускалось; модели/датасеты не
скачивались; pre-training артефакты не изменялись.**

## 0. Зафиксированные решения

- Основная модель: **Qwen/Qwen2.5-0.5B-Instruct** (Apache-2.0, ~0.5B).
- SFT-датасет: **HuggingFaceH4/ultrachat_200k** (MIT), подмножество **3–5k диалогов**.
- DPO-датасет: **Intel/orca_dpo_pairs** (Apache-2.0), подмножество **1–2k пар**.
- SFT: первоначально **500 шагов**; DPO: первоначально **300 шагов**.
- Число шагов НЕ окончательное: остановка/продолжение — по метрикам (val loss,
  rewards) и оценке поведения; чекпоинты сохраняются по ходу.
- Оборудование: локальная RTX 2070 SUPER 8 GB; Kaggle/Colab на этом этапе не
  используются.
- Диск (перепроверено 23 декабря): **E: свободно 193 ГБ** (обещанные 100–200 ГБ
  готовы), D: 172 ГБ — резерв; **C: только 14 ГБ** — туда модели не качаем:
  HF-кэш перенаправляется на E: через `HF_HOME` (см. п. 4 и гейт в шаге 2);
  тяжёлые датасеты — через streaming, полные — только при необходимости.
- Состояния оценки: **instruct** (Qwen2.5-0.5B-Instruct) → **sft** → **dpo**.

---

## 1. Аудит текущего состояния (Task 1, выполнен)

- Структура, зависимости, скрипты, форматы checkpoint — без изменений с первого
  плана; дополнено: установлен `huggingface-hub 2.8.0` (мажор 2.x — с классическим
  transformers 4.x конфликтует, но pip резолвит на transformers 5.x без даунгрейда).
- **Диск (факты 23 декабря): E: свободно 193/932 ГБ (80%), D: 172/932 ГБ,
  C: 14/232 ГБ (94% занято!)**. Дефолтный HF-кэш — `C:\Users\totos\.cache\huggingface`
  (сейчас 12 МБ) — на C: модели не качаем: `HF_HOME=E:\ai_project\.hf_cache`
  выставляется в scripts/check_env.py и download_base.py до импортов transformers.
  Бюджет этапа: instruct-модель ~1 ГБ + merged SFT ~1 ГБ + датасеты ≤0.5 ГБ +
  адаптеры/логи ≪0.1 ГБ → суммарно <3 ГБ — на E: с запасом. Temp-исходники
  аудита (17 МБ на C:) удалены.
- **Turing (cc 7.5): fp16 — да, bf16 — нет**; CUDA 12.4; VRAM свободно 6.96/8 GiB.
- Формат pre-training checkpoint: `torch.save({...})` с model/optimizer/scheduler/
  model_config/train_config/tokenizer_dir/rng; `weights_only=True` — стабилен,
  post-training его не меняет.
- Требование темы 10: SFT и DPO с LoRA на небольшой открытой модели + показать
  смещение поведения.

## 1.1. Зависимости: проверка по исходникам, а не только dry-run (Task 7)

Метод: `pip download --no-deps trl==1.20.0 transformers==5.27.1 peft==0.22.0`
(только скачивание исходников в temp для инспекции; пакеты НЕ устанавливались,
модели/датасеты НЕ скачивались), далее разбор исходников wheel'ов.

Подтверждённые сигнатуры/поведение:

| Вопрос | Источник (файл:строка в wheel) | Результат |
|---|---|---|
| DPOTrainer принимает `model: str/PreTrainedModel/PeftModel`, `ref_model=None`, `peft_config`, `eval_dataset` | trl/trainer/dpo_trainer.py:547 | ✓ |
| DPO поверх merged-SFT: передача `PeftModel` + `peft_config` вместе **запрещена**, ошибка прямо предписывает «merge and unload the existing adapter, save the resulting base model, and then pass that base model along with the new peft_config» | dpo_trainer.py:672–677 | ✓ официальный путь = merge_and_unload |
| При `ref_model=None` и PEFT-модели: **отдельный reference-модель в памяти не создаётся** — «the reference model is not needed since the adapter can be disabled to revert to the initial model», `self.ref_model = None` | dpo_trainer.py:1039–1044 | ✓ одна копия весов |
| Reference-логиты считаются через `use_adapter(model, adapter_name=None)` (адаптеры отключены) → **reference = merged SFT-модель**, а не instruct-модель | dpo_trainer.py:1374–1387 (`compute_ref_log_probs`) | ✓ |
| `precompute_ref_log_probs=True` — ref-логиты считаются один раз до обучения и хранятся в датасете | dpo_config.py:234, dpo_trainer.py:915 | ✓ экономия VRAM |
| DPOConfig: `beta` (:305), `max_length` (:200), `precompute_ref_log_probs` (:234), `loss_type` — список (:252) | dpo_config.py | ✓ |
| SFTConfig: `assistant_only_loss` (sft_config.py:279), `completion_only_loss` (:267), `max_length` (:206), `packing` (:226) | sft_config.py | ✓ |
| assistant_only_loss: маскирование через `apply_chat_template(..., return_assistant_tokens_mask=True)`, затем `labels[mask==0] = -100` — лосс только на ответах ассистента | sft_trainer.py:416, 430–431 | ✓ |
| Если в шаблоне нет `{% generation %}`-маркеров, TRL подменяет шаблон на training-версию с маркерами (`get_training_chat_template` → «patched chat template ... includes {% generation %}/{% endgeneration %} markers») | sft_trainer.py:1063–1065, chat_template_utils.py | ✓ механизм есть; применимость к Qwen-шаблону — смоук-тест |
| EOS/стоп-токены: end-of-turn токен шаблона автоматически добавляется в `generation_config.eos_token_id`; предупреждение, если stop-токен вне маски лосса | sft_trainer.py:1085–1097 | ✓ |
| Pad token зеркалится в `model.config` и `generation_config` | sft_trainer.py:1110+ | ✓ |
| fp16: Trainer **не создаёт GradScaler сам** — «We rely on accelerate for autocast», mixed_precision делегирован accelerate (scaler внутри accelerate) | transformers/trainer.py:2266–2276 | ✓ ручной GradScaler НЕ добавлять |
| `gradient_checkpointing_enable` вызывается тренером; в trl для transformers<5 требуется `use_reentrant=False` при PEFT | trainer.py:1532–1541, dpo_trainer.py:800–808 | ✓ |
| peft 0.22: `merge_and_unload(progressbar, safe_merge, adapter_names)` в `peft/tuners/tuners_utils.py` (доступен через PeftModel); `disable_adapter` в peft_model.py | tuners_utils.py, peft_model.py | ✓ (вызов через PeftModel — смоук-тест) |

`use_adapter` — контекстный менеджер peft, импортируется в dpo_trainer.py:75.

## 1.2. Минимальный smoke-test (подготовлен, запуск после установки)

`post_training/scripts/smoke_test.py` (не запускался — пакеты не устанавливались).
Проверяет: версии стека; загрузку модели fp16 + chat template; LoRA + SFT
forward/backward c `assistant_only_loss=True` (2 шага, проверка маскировки labels);
сохранение/загрузку адаптера; `merge_and_unload` → merged-модель; DPO с
`ref_model=None` + `precompute_ref_log_probs=True` + **численную проверку, что
reference == merged SFT** (`logits(policy, disable_adapter()) == logits(merged SFT)`,
diff < 1e-3) и что после 2 шагов DPO политика изменилась; пик VRAM.
Критерий: exit 0.

---

## 2. Базовые модели (Task 2 — решение зафиксировано)

Проверено через HF API (23 декабря): лицензии, gated-статус.

| Модель | Параметры | Лицензия | VRAM fp16 (веса) | Решение |
|---|---|---|---|---|
| **Qwen/Qwen2.5-0.5B-Instruct** | ~0.5B | **apache-2.0** | ~1.0 GB | **ОСНОВНАЯ** |
| HuggingFaceTB/SmolLM2-360M-Instruct | ~0.36B | apache-2.0 | ~0.7 GB | резерв (легче) |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | ~1.7B | apache-2.0 | ~3.4 GB | кандидат v2 (плотно по VRAM для DPO) |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | ~1.1B | apache-2.0 | ~2.2 GB | кандидат v2 |
| meta-llama/Llama-3.2-1B-Instruct | ~1.2B | llama3.2 community (не Apache) | ~2.4 GB | исключена (лицензия) |
| Phi-3.5-mini (3.8B) | MIT | ~7.6 GB | — | исключена (VRAM) |

Архитектура qwen2 (RMSNorm + SwiGLU + GQA) — концептуально параллельна нашей
собственной модели; это полезная параллель для отчёта.

## 3. Датасеты (Task 3 — решение зафиксировано)

Лицензии подтверждены по YAML-шапкам карточек; сплиты — через HF parquet API.

| Датасет | Лицензия | Сплиты (проверено) | Подмножество |
|---|---|---|---|
| **ultrachat_200k** (SFT) | **MIT** | config `default`: train_sft, train_gen, test_sft, test_gen | 3–5k диалогов из train_sft |
| **orca_dpo_pairs** (DPO) | **apache-2.0** | config `default`, train: **12 859 строк** | 1–2k пар |
| ultrafeedback_binarized (DPO-резерв) | MIT | config `default`: train_prefs, train_gen, test_prefs, test_gen | резерв |
| argilla/uf-binarized-preferences-cleaned | MIT | default/train | резерв |
| no_robots | **cc-by-nc-4.0** (некомм.) | — | не используем |
| OpenHermes-2.5, smoltalk | лицензия в карточке НЕ подтверждена fetched-фрагментом | — | исключены до проверки |

Поля датасетов (ultrachat: messages-диалоги; orca: system/question/chosen/rejected;
ultrafeedback: prompt/chosen/rejected-списки) проверяются **assert'ами в
prepare-скриптах** (fail-fast) — это надёжнее план-проверки; схемы не угадываются.

Очистка (как на этапе TinyStories): пустые/дегенеративные ответы, non-English,
дедуп по хешу (prompt+response), сплит train/val до обучения, проверка пересечений
хешей = 0, `stats.json` с числами фильтрации, sha256 исходных файлов, запись
`revision` датасета.

---

## 4. Pipeline (Task 4 — обновлён по итогам техпроверки)

```
mini_llm_v2/post_training/
├── PLAN.md                        # этот документ
├── configs/
│   ├── sft_config.yaml
│   ├── dpo_config.yaml
│   └── eval_prompts.json          # 24 инструкции (см. п. 5)
├── scripts/
│   ├── check_env.py               # версии, VRAM, диск (лёгкая проверка)
│   ├── download_base.py           # снапшот instruct-модели, meta.json (revision)
│   ├── prepare_sft_data.py        # streaming 3–5k → очистка/дедуп/сплит → stats
│   ├── prepare_dpo_data.py        # orca 1–2k → очистка/дедуп/сплит → stats
│   ├── train_sft.py               # TRL SFTTrainer, LoRA, fp16, assistant_only_loss
│   ├── merge_sft.py               # merge_and_unload → checkpoints/sft_merged/ (+ sha256)
│   ├── train_dpo.py               # DPOTrainer от merged-SFT, ref_model=None, precompute
│   ├── evaluate.py                # instruct/sft/dpo × промпты × фикс. параметры
│   └── smoke_test.py              # ТЕХПРОВЕРКА стека (написан, запуск после шагов 1–3)
├── checkpoints/
│   ├── base/meta.json             # repo_id + revision
│   ├── sft/                       # adapter (safetensors) + trainer_state.json
│   ├── sft_merged/                # merged SFT-веса (основа DPO; ~1 ГБ) + sha256
│   └── dpo/                       # DPO-адаптер + trainer_state.json
├── data/ (raw/ + sft/ + dpo/: jsonl, stats.json, sha256, revisions)
└── logs/ (sft/, dpo/, eval/: CSV-метрики, generations_{instruct,sft,dpo}.jsonl)

```
HF-кэш моделей: НЕ на C: (там 14 ГБ свободно), а `HF_HOME=E:\ai_project\.hf_cache`
— задаётся в check_env.py / download_base.py ДО импортов transformers/hf_hub;
иначе Qwen уйдёт на системный диск и упрётся в его лимит.
```

**DPO-pipeline (проверен по исходникам TRL 1.20.0):**

1. Загрузить Qwen2.5-0.5B-Instruct (fp16).
2. SFT: `get_peft_model` (LoRA r=16) → обучение → `save_pretrained` (адаптер).
3. `merge_and_unload()` → `save_pretrained(checkpoints/sft_merged/)` — «SFT-модель»
   в полноценных весах (это требование самого TRL: PeftModel + peft_config вместе
   запрещены, ошибка предписывает merge → save → передать как base).
4. DPO: загрузить merged-SFT как обычную модель, передать в DPOTrainer с
   `peft_config` (НОВЫЙ LoRA) и **`ref_model=None`**:
   - `trainer.ref_model = None` — отдельная reference-модель не создаётся
     (dpo_trainer.py:1039–1044);
   - ref-логиты = forward с отключённым DPO-адаптером (`use_adapter(None)`)
     → **reference = merged SFT-модель, одна копия весов в VRAM** (1374–1387);
   - `precompute_ref_log_probs=True` — ref-логиты считаются один раз (для 1–2k пар
     это секунды) и не пересчитываются на каждом шаге;
   - численная проверка reference встроена в smoke_test (diff < 1e-3 против
     merged-SFT) — исключает обучение «от instruct-модели».

## 5. Оценка (Task 5 — расширено)

**Состояния:** `instruct` → `sft` → `dpo`. Одинаковые промпты, параметры, лимиты
длины; каждое состояние — отдельный jsonl.

**Набор: 24 инструкции, 5 категорий × 4–5 шт.** (configs/eval_prompts.json):
1. Формат: ровно N пунктов списка; ответ одним предложением; строго JSON
   `{"answer": ...}`; ответ начинаться с заданного слова.
2. Простые вопросы: факты начального уровня.
3. Многоходовые: 2–3 шага в одном запросе («спроси X, затем Y, затем резюме»);
   диалог с уточнением из 2 ходов.
4. Неоднозначные: запрос без критерия («напиши что-нибудь интересное о море»).
5. Недостаток информации: вопрос без однозначного факта → корректное «не знаю» +
   объяснение, а не выдумка.

**Параметры генерации (для всех состояний одинаковые):** greedy (temperature=0) —
основной; + 1 сэмпл temperature=0.7, top_p=0.9, seed=1234; max_new_tokens=128.

**Объективные метрики:**
- format compliance: регэксп-проверки категории 1 (доля выполнения по каждой
  инструкции, усреднённая);
- held-out preference-оценка: `eval_dataset` DPOTrainer'а (отложенные 100 пар orca)
  → val-метрики rewards/accuracies/margins на новых парах (поддержка подтверждена
  сигнатурой DPOTrainer) — сравнивается dpo против sft-политики;
- SFT val loss/perplexity на held-out диалогах: instruct vs sft;
- повторы: доля повторяющихся 4-грамм; средняя длина ответа.

**Субъективная оценка (помечена явно как субъективная):** side-by-side таблица
трёх состояний по критериям «следует инструкции / полезно / корректно отказывается»,
на отдельных примерах «до/после».

---

## 6. Пошаговый план (Task 6 — зафиксирован)

| Шаг | Действие | Выход | Время (оценка) |
|---|---|---|---|
| 1 | `pip install transformers peft trl datasets accelerate` (версии из dry-run: transformers 5.27.1, trl 1.20.0, peft 0.22.0, datasets 5.2.0, accelerate 1.16.0) → requirements-post_training.txt | окружение | 5–10 мин |
| 2 | Гейт диска: ≥10 ГБ свободно на E: + `HF_HOME` на E:; `download_base.py` → instruct-модель (~1 ГБ), meta.json (revision) | checkpoints/base/ | 10 мин |
| 3 | **`smoke_test.py` — ГЕЙТ**: без exit 0 дальнейшие шаги не начинаются | лог | 15–20 мин |
| 4 | `prepare_sft_data.py`: ultrachat_200k train_sft, streaming, 3–5k диалогов → очистка/дедуп/сплит → stats.json + sha256 | data/sft/ | 20–30 мин |
| 5 | `train_sft.py`: 500 шагов (по метрикам можно продолжить/остановить), LoRA r=16, batch 2×accum 8, seq 512, lr 1e-4 | checkpoints/sft/ | 30–90 мин |
| 6 | `merge_sft.py`: merge_and_unload → checkpoints/sft_merged/ + sha256 | merged-веса | 5 мин |
| 7 | `evaluate.py`: instruct/sft × 24 промпта | generations, метрики | 10 мин |
| 8 | `prepare_dpo_data.py`: orca 1–2k пар → сплит (100 отложенных) → stats | data/dpo/ | 20 мин |
| 9 | `train_dpo.py`: 300 шагов (регулируемо), beta=0.1, precompute_ref_log_probs, eval на отложенных 100 парах | checkpoints/dpo/ | 40–120 мин |
| 10 | `evaluate.py`: dpo-состояние + held-out preference-метрики | generations_dpo | 10 мин |
| 11 | Отчёт + журнал гипотез (H010+) | post_training/report.md | 30 мин |

Гейт-логика шагов 5/9: метрики каждые N шагов; если val loss растёт N подряд —
стоп; продолжение — `resume_from_checkpoint`. Это фиксирует «шаги не окончательные».

## 7. Техническая проверка реализуемости — сводка

**Подтверждено (по исходникам trl 1.20.0 / transformers 5.27.1 / peft 0.22.0):**
- DPO от merged-SFT с новым LoRA и reference=merged-SFT: официальный, прямо
  предписанный путь; **одна копия весов в VRAM** (ref через отключение адаптеров);
- `precompute_ref_log_probs` дополнительно убирает ref-проходы из обучения;
- `assistant_only_loss` маскирует системные/пользовательские части (labels=-100)
  через assistant_tokens_mask из chat template; TRL сам подставляет training-шаблон
  с `{% generation %}`-маркерами;
- EOS chat-шаблона автоматически попадает в `eos_token_id` генерации;
- fp16 управляется через accelerate (GradScaler внутри accelerate) — ручной
  GradScaler не добавляем; gradient checkpointing поддержан (use_reentrant=False);
- eval_dataset у DPOTrainer → отложенные preference-метрики (rewards/accuracies);
- экспорты `SFTTrainer/SFTConfig/DPOTrainer/DPOConfig` подтверждены в trl 1.20.0.

**Неподтверждённые предположения (закрываются smoke_test.py, гейт шага 3):**
- training-шаблон TRL применим к конкретному Qwen2.5 chat template (механизм есть,
  список семейств — проверить фактически);
- `PeftModel.merge_and_unload()` делегируется в BaseTunerModel — проверить вызовом;
- фактический пик VRAM при batch 2×seq 512 (оценка ~3–4.5 ГБ) — измерить;
- fp16-стабильность DPO-лосса на Turing (GradScaler из accelerate) — измерить.

**Потенциальные проблемы:** OOM на logits (vocab 151k у Qwen) → batch 2 + accum;
дрейф после DPO → следить за margins, ранняя остановка; API-расхождения trl 1.x
с туториалами → только исходники/смоук; медленные замеры из-за desktop-нагрузки
GPU (см. аудит) — тайминги мерить с sync и повторами.

**Рекомендуемые настройки:** LoRA r=16, alpha=32, dropout 0.05, target
q/k/v/o/gate/up/down; SFT: lr 1e-4, batch 2×accum 8, max_length 512,
assistant_only_loss=True, packing=False, fp16; DPO: lr 5e-5, beta=0.1,
max_length 512, max_prompt_length 256, precompute_ref_log_probs=True,
loss_type=sigmoid.

**Окончательная последовательность:** шаги 1–11 из таблицы выше, с гейтом на
smoke_test и регулируемыми шагами.

## 8. Риски и ограничения

| Риск | Влияние | Митигация |
|---|---|---|
| trl 1.x / transformers 5.x API-чёрные углы | падение тренеров | smoke_test как гейт; при блокерах — пин старых версий (downgrade huggingface-hub, проверено pip) |
| fp16 (Turing, нет bf16) | нестабильность DPO-лосса | accelerate-GradScaler, clip 1.0, при проблемах lr↓/beta↑ |
| VRAM: logits 151k vocab | пики памяти | batch 2 + accum 8, seq 512, gradient checkpointing |
| Диск: E: 193 ГБ — достаточно (бюджет этапа <3 ГБ); риск — дефолтный HF-кэш на C: (14 ГБ) | качание моделей на C: упрётся | HF_HOME → E:\ai_project\.hf_cache (гейт в шаге 2); streaming для больших датасетов |
| Desktop-нагрузка на единственную GPU | дрожание таймингов замеров | замеры с sync + повторами (методика аудита) |
| Дрейф после DPO | «съезжает» поведение | rewards/margins в логах, ранняя остановка, малый lr |
| Chat template некорректен | деградация SFT | assistant_only_loss + auto-EOS TRL + проверка маски в smoke |
| no_robots (CC-BY-NC) / непроверенные лицензии | юридическая неопределённость | исключены; используем MIT/Apache |

## Открытые вопросы → закрыты решениями (п. 0). Оставшиеся:
- Размер SFT-подмножества внутри 3–5k: старт 3k, расширение по метрикам.
- Порядок DPO-датасета: старт orca (1–2k), ultrafeedback — при нехватке качества.
