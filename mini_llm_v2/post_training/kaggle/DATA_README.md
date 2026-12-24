# Данные для Kaggle: как подготовить мини-датасет

На Kaggle нужно загрузить **только** инференс-данные scaling-эксперимента
(корпус целиком не нужен — обучение идёт по предтокенизированным ids):

```
mini_llm_v2_data/
  train_ids.npy        (~73 МБ, int32 windows уже не хранятся — PackedTokenDataset нарежет сам)
  val_ids.npy          (~0.7 МБ)
  tokenizer/           (4 файла токенизатора BPE, несколько МБ)
```

Локальная сборка zip (Windows, из корня репозитория mini_llm_v2):

```bash
cd mini_llm_v2
python -c "
import zipfile, os
with zipfile.ZipFile('mini_llm_v2_data.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    z.write('data/processed/train_ids.npy')
    z.write('data/processed/val_ids.npy')
    for f in os.listdir('data/processed/tokenizer'):
        z.write(f'data/processed/tokenizer/{f}', f'data/processed/tokenizer/{f}')
print('готово:', os.path.getsize('mini_llm_v2_data.zip')/2**20, 'MiB')
"
```

Затем на kaggle.com: Datasets -> New Dataset -> загрузить zip -> назвать
`mini-llm-v2-data`. В ноутбуке-оркестраторе подключить через Add Input.

PackedTokenDataset читает .npy memmap'ом — распаковка не требуется, но
оркестратор копирует каталог в рабочую директорию для относительных путей.

**Не загружать в Kaggle Dataset**: checkpoints, .venv, .hf_cache, run-каталоги.
