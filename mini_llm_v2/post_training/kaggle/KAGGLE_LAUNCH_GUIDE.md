# KAGGLE_LAUNCH_GUIDE.md — запуск обучения 60M на Kaggle с нуля

Инструкция для первого запуска. Время на подготовку: ~30 минут. Каждое действие
привязано к конкретному элементу интерфейса Kaggle.

---

## Часть I. Разовая подготовка (один раз)

### Шаг 0. Аккаунт

1. Открой https://www.kaggle.com → кнопка **Register** (справа вверху).
2. Зарегистрируйся по email или через Google-аккаунт.
3. **Обязательно подтверди телефон**: Settings → вкладка **Phone Verification**
   (https://www.kaggle.com/settings → Account → Phone Verification). Без
   подтверждённого телефона Kaggle не даст GPU.

Ожидаемый результат: залогиненный аккаунт с галочкой на Phone Verification.

### Шаг 1. Загрузить код проекта (один из трёх вариантов)

**Вариант A — приватный GitHub + Kaggle Secret (рекомендуется, код остаётся закрытым):**

1. На GitHub открой репозиторий → Settings → Developer settings
   (https://github.com/settings/personal-access-tokens) → **Generate new token
   (fine-grained)**.
2. Token name: `kaggle-mini-llm`; Repository access: **Only select repositories**
   → выбери `mini_llm_v2`; Permissions → Repository permissions → Contents:
   **Read-only**. Срок действия — 30 дней достаточно.
3. Скопируй токен (показывается один раз).
4. На Kaggle: https://www.kaggle.com/settings → раздел **Secrets** → **Add a
   secret**: Label = `GITHUB_TOKEN`, Value = вставленный токен.
5. В ноутбуке токен подхватится через `UserSecretsClient` и передаётся git'у
   через **временный GIT_ASKPASS-скрипт** (создаётся в /tmp с правами 0o700,
   удаляется сразу после клонирования — и при успехе, и при ошибке). Токен не
   попадает: в URL clone, в аргументы командной строки, в `.git/config`, в вывод
   и traceback (маскируется). Ноутбук проверяет чистоту `.git/config` assert'ами
   и печатает «проверки утечки: .git/config чист».

**Вариант B — публичный GitHub:** сделай репозиторий публичным (Settings →
Danger Zone → Change visibility → Public). Ничего больше не нужно. Минус: код
виден всем.

**Вариант C — ZIP-архив, полностью без интернета и без Git:**

1. Локально, из каталога **выше** `mini_llm_v2`, упакуй проект **без тяжёлых
   каталогов**. В PowerShell:
   ```powershell
   cd E:\ai_project
   python -c "
   import zipfile, os
   # каталоги-исключения (проверка по нормализованному пути, без ad-hoc арифметики
   # строк: rel + '/'.startswith(...) в старой версии вызывала TypeError str+bool)
   skip_dirs = {'.git', '.hf_cache', '.venv', '__pycache__', 'backups', 'literature'}
   skip_subpaths = (
       'mini_llm_v2/checkpoints', 'mini_llm_v2/data/processed',
       'mini_llm_v2/post_training/.venv', 'mini_llm_v2/post_training/runs',
       'mini_llm_v2/post_training/data', 'mini_llm_v2/post_training/checkpoints',
       'mini_llm_v2/post_training/logs', 'mini_llm_v2/.tmp_smoke',
   )
   bad_ext = ('.pt', '.npy', '.log', '.zip')
   with zipfile.ZipFile('mini_llm_v2_code.zip', 'w', zipfile.ZIP_DEFLATED) as z:
       for root, dirs, files in os.walk('mini_llm_v2'):
           rel = root.replace(os.sep, '/')
           dirs[:] = [d for d in dirs if d not in skip_dirs]        # не спускаться в исключённые
           if any(rel == sp or rel.startswith(sp + '/') for sp in skip_subpaths):
               dirs[:] = []
               continue
           for f in files:
               if f.endswith(bad_ext):
                   continue
               z.write(os.path.join(root, f), os.path.join(root, f).replace(os.sep, '/'))
   print('OK')
   "
   ```
   Ожидаемый размер: 100–300 КБ (только код и конфиги).
2. Дальше — «Загрузить как Dataset» (Шаг 3), файл зальётся вместе с данными.

### Шаг 2. Подготовить Dataset с данными обучения

Датасет содержит только предтокенизированные ids и токенизатор (~74 МБ).

1. Локально в PowerShell (из каталога выше `mini_llm_v2`):
   ```powershell
   cd E:\ai_project
   python -c "
   import zipfile, os
   with zipfile.ZipFile('mini_llm_v2_data.zip', 'w', zipfile.ZIP_DEFLATED) as z:
       z.write('mini_llm_v2/data/processed/train_ids.npy')
       z.write('mini_llm_v2/data/processed/val_ids.npy')
       for f in os.listdir('mini_llm_v2/data/processed/tokenizer'):
           z.write(f'mini_llm_v2/data/processed/tokenizer/{f}',
                   f'mini_llm_v2/data/processed/tokenizer/{f}')
   print('размер МБ:', round(os.path.getsize('mini_llm_v2_data.zip')/2**20, 1))
   "
   ```
   Ожидаемый результат: файл ~70 МБ.
2. На Kaggle: https://www.kaggle.com/datasets → кнопка **New Dataset**.
3. Drag-and-drop файла `mini_llm_v2_data.zip` в окно загрузки (zip распакуется
   автоматически; если нет — включи переключатель «Archive» внизу).
4. Title: `mini-llm-v2-data`. Visibility: **Private**. Кнопка **Create**.

Ожидаемый результат: страница датасета с файлами `train_ids.npy`,
`val_ids.npy`, `tokenizer/...` в списке Files.

Если выбран Вариант C (код из ZIP): повтори то же с `mini_llm_v2_code.zip` →
отдельный датасет `mini-llm-v2-code`. Важно: архив должен содержать каталог
`mini_llm_v2/` на верхнем уровне (команда выше упаковывает именно так, из
каталога выше проекта) — ноутбук проверяет структуру после распаковки.

---

## Часть II. Запуск сессии

### Шаг 3. Создать Notebook

1. https://www.kaggle.com/code → кнопка **New Notebook**.
2. Откроется пустой ноутбук. Кнопка **File → Import Notebook** — если хочешь
   загрузить готовый оркестратор `mini_llm_v2/post_training/kaggle/
   kaggle_60m_orchestrator.ipynb` (Upload с локального диска). Можно и с пустым:
   скопируй содержимое ячеек из оркестратора вручную.

### Шаг 4. Включить GPU

1. Справа: панель **Session options** (кнопка ⚙ или стрелка справа) →
   **Accelerator** → выбрать **GPU T4 x2**.
2. Если **GPU T4 x2** недоступна (квота исчерпана/нет свободных) — выбери
   **GPU P100** (одна карта) и продолжай: код сам определит 1 GPU. Двух-GPU
   прогон в этом случае будет не быстрее — можно дождаться T4 x2.
3. **Internet** (там же, Session options → Internet): **On** — нужен для Git
   (Варианты A/B). Для Варианта C можно Off.
4. Проверь, что.Environment не сломался: любая ячейка → `import torch` должна
   выполняться.

Ожидаемый результат: вверху ноутбука бейдж «GPU T4 x2» (или P100) и включённый
Internet.

### Шаг 5. Подключить Dataset

1. Справа: **Input** (или кнопка **+ Add Input**).
2. Вкладка **Your Work / Datasets** → найди `mini-llm-v2-data` → **+**.
3. Если Вариант C: добавь также `mini-llm-v2-code`.
4. Закрой панель Input.

Ожидаемый результат: в панели Input перечислены подключённые датасеты; пути
вида `/kaggle/input/mini-llm-v2-data/...`.

---

## Часть III. Выполнение ячеек

Ячейки оркестратора выполняются **строго по порядку**, каждая до успешного
завершения. Порядок и что проверяет каждая:

| # | Ячейка | Что делает | Ожидаемый результат |
|---|---|---|---|
| 1 | Шаг 1: код проекта | git clone (или unzip) + проверка токен-утечки | `cwd: /kaggle/working/mini_llm_v2`, «токен в .git/config: НЕТ» |
| 2 | Шаг 2: зависимости | pip, torch, nccl, CUDA (без данных) | `nccl доступен: True`, `CUDA OK` |
| 3 | Шаг 3: GPU | count, имена, VRAM | `GPU 0/1: Tesla T4 ...` |
| 4 | Шаг 4: данные | найти датасет, копировать, проверить форматы | `train_ids: shape=(...), dtype=int32`, `tokenizer vocab_size: 8192 (протокол: 8192) OK`, `Данные скопированы и проверены` (vocab != 8192 останавливает запуск — чужой токенизатор) |
| 5 | Шаг 5: smoke | torchrun, 6 шагов | строки `step 1..6`, `[eval] step 6`, `SUMMARY` |
| 6 | Шаг 5: гейт | asserts (в т.ч. world_size==NPROC) | `SMOKE PASS ✓` |
| 7 | Шаг 5b: benchmark | 60 шагов, оценка полного прогона | «train: X мин; eval: Y мин; ИТОГО ~Z ч» |
| 8 | Шаг 6: полный прогон | только RUN_FULL=True | `SUMMARY` с best_val_loss |
| 9 | Шаг 7: итоги | критерии успешности + список файлов | «ИТОГ: УСПЕХ» |

**Проверка «действительно две GPU»** — два признака:
1. Ячейка 3 напечатала две строки `GPU 0:` и `GPU 1:`.
2. В summary smoke (ячейка 6): `"world_size": 2, "per_gpu_batch": 16,
   "effective_batch": 32`. Если `world_size: 1` при двух видимых GPU — что-то
   пошло не так (см. «Часть VI»).

**Интерпретация smoke-теста:**
- `SMOKE PASS ✓` — инфраструктура работает; val loss после 6 шагов будет ~8
  (модель ещё не обучена) — это нормально, **снижение val loss в smoke не
  ожидается и не является критерием**; смысл smoke — конечность loss/градов,
  корректный effective batch, world_size, seed.
- Точная оценка времени — только после benchmark-ячейки (60 шагов): она
  показывает **отдельно** время обучения и время валидации и рассчитывает
  полный прогон как `train_с/шаг × 2000 + eval_с/вызов × 10` (10 периодических
  eval: последний совпадает с финальным шагом, дополнительного вызова нет).
  `train_с/шаг` — чистое train-время шага (замер с CUDA-sync, eval-время в него
  НЕ входит и учтено отдельно), поэтому двойного учёта eval нет.
- Оценка по 6 шагам smoke не используется (прогрев CUDA искажает среднее).

### Шаг 6. Полное обучение

1. Убедись, что smoke-гейт прошёл (`SMOKE PASS ✓`) и benchmark-оценка (Шаг 5b)
   показала ожидаемую длительность полного прогона (train + eval раздельно).
2. В ячейке Шаг 6 поменяй `RUN_FULL = False` на `RUN_FULL = True`.
3. Запусти ячейку. Длительность — по оценке benchmark-ячейки (реальные T4
   могут отличаться; checkpoint пишется каждые 500 шагов, см. Часть V).

Ожидаемый результат в конце: `SUMMARY: {"steps_done": 2000, ..., "best_val_loss": ...}`.

---

## Часть IV. Результаты

### Шаг 7. Сохранить и скачать

1. Кнопка **Save Version** (справа вверху) → **Save & Run All (Commit)** → Save.
   Все файлы из `/kaggle/working/` попадут в Output версии.
   Альтернатива без перезапуска: **Save Version → Quick Save** — сохранит
   текущее состояние и output.
2. Скачать локально: страница версии ноутбука → вкладка **Output** → по файлам
   кнопка скачивания. Файлы:
   - `full_60m/checkpoint.pt` (~0.9 ГБ: модель+optimizer) — для resume/анализа;
   - `full_60m/checkpoint_best.pt` (лучший по val loss) — **главный** файл;
   - `full_60m/metrics.csv` — кривые train/val (для сравнения с Small/Medium/Large);
   - `full_60m/ddp_summary.json` — итоговые метрики прогона;
   - `smoke_60m/...` — лог smoke (для отчёта).

3. Минимальный набор для анализа эксперимента: `checkpoint_best.pt`,
   `metrics.csv`, `ddp_summary.json`.

---

## Часть V. Если сессия прервалась

Каждые N шагов (save_every=500) тренер пишет `full_60m/checkpoint.pt`. Если
сессия умерла до завершения:

1. Создай новую сессию того же ноутбука (кнопка **Run** в сохранённой версии
   или новый Notebook → Import).
2. Повтори ячейки 1–4 (код, зависимости, GPU, данные) — они обязательны,
   environment сессии не сохраняется.
3. **Важно**: `/kaggle/working/` умирает вместе с сессией. Если ты успел сделать
   Quick Save версии — checkpoint можно взять из Output прошлой версии:
   подключи свой ноутбук как Input (Input → Your Work → Notebooks → версия),
   скопируй файл:
   ```python
   import shutil, glob
   src = glob.glob("/kaggle/input/*/full_60m/checkpoint.pt")   # ноутбук-версия как input
   assert src, "checkpoint прошлой версии не найден"
   os.makedirs("/kaggle/working/full_60m", exist_ok=True)
   shutil.copy2(src[0], "/kaggle/working/full_60m/checkpoint.pt")
   ```
4. Ячейка Шаг 6b: `RESUME = True` → запусти. Тренер продолжит с сохранённого
   шага (model/optimizer/scheduler/RNG), доедет до 2000 и допишет summary.

Эквивалентность resume проверена локально: прогон 5 шагов -> новая сессия ->
resume до 8 шагов даёт тот же val loss, что непрерывные 8 шагов (расхождение
6e-08 — float-шум; веса/optimizer/scheduler совпадают до 1e-07). Порядок данных
после resume тоже проверен (test_resume_data.py: батчи содержимо идентичны
непрерывному прогону, включая resume через границу эпохи — test_epoch_boundary.py).
Ограничение: resume с dropout>0 на multi-GPU восстанавливает всем rank RNG rank 0
(в текущем протоколе dropout=0, тренер упадёт с понятной ошибкой при попытке).

---

## Часть VI. Типовые проблемы

| Симптом | Причина | Действие |
|---|---|---|
| `CUDA out of memory` на старте | на GPU чужой процесс/другая карта | перезапусти сессию (Runner → Restart); проверь GPU в ячейке 3 |
| `nccl доступен: False` | не тот образ/не включён GPU | убедись, что Accelerator включён до запуска ячейки 2 |
| `git clone failed` | токен истёк/нет доступа | пересоздай токен, обнови Secret |
| `Dataset ... не найден` | не подключён Input | Шаг 5 части II, потом перепрогони ячейку 4 |
| smoke: `world_size != NPROC` | torchrun упал и остался 1 процесс | смотри stderr torchrun выше; перезапусти сессию |
| Сессия перезапустилась сама | 12-часовой лимит / бездействие | Часть V (resume) |
| Квота GPU исчерпана (30 ч/нед) | лимит Kaggle | ждать сброса недели или догонять локально |

---

## Часть VII. Критерии успешности эксперимента

Прогон считается технически успешным, если (проверяет ячейка Шаг 7):
1. `steps_done` == `max_steps_config` (для full: незавершённый прогон НЕ признаётся
   успешным — продолжи через RESUME, Шаг 6b);
2. `loss_finite` и `grads_finite` == True (нет NaN/Inf);
3. `checkpoint_best.pt` существует (тренер сохраняет при каждом улучшении best val loss);
4. `metrics.csv` содержит train- и val-строки, все значения численно конечны
   (NaN/Inf в любой строке = провал);
5. `best_val_loss`, `train_loss_mean_last_log` (среднее ПОСЛЕДНЕГО log-интервала,
   как train-строки metrics.csv в src/train.py — не среднее за весь прогон),
   `grad_norm_last` конечны.

Ячейка Шаг 7 проверяет smoke/bench/full РАЗНЫМИ наборами критериев и печатает
«SMOKE/BENCH/FULL: УСПЕХ» или «НЕ ПРОЙДЕН — причины» по каждому прогону отдельно.

**Монотонное снижение val loss не требуется** (ранние шаги могут колебаться —
это нормально). Сравнение итогового val loss с точками Small/Medium/Large —
предмет анализа после прогона, а не гейта запуска.

---

## Часть VIII. Что прислать для анализа

После успешного прогона — файлы (Часть IV.2):
1. `ddp_summary.json` (там best_val_loss — главный итог);
2. `metrics.csv` (кривые для сопоставления с Small/Medium/Large);
3. `checkpoint_best.pt` (для eval-прогонов и генераций; не нужен, если только метрики).

И textual: точную команду запуска (`torchrun ...` из ячейки Шаг 6) и число GPU
сессии (из вывода ячейки 3) — для воспроизводимости в отчёте.
