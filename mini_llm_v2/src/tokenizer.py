# Hugging Face tokenizers — BPE с ByteLevel pre-tokenizer / decoder
#
# Почему ByteLevel: алфавит из 256 байтов гарантирует, что ЛЮБой Unicode-текст
# кодируется без <UNK>, а декодирование точно восстанавливает исходную строку
# (round-trip). ByteLevel алгоритм из GPT-2 (Radford et al., 2019).
#
# Используется tokenizers>=0.20,<1.0: в 1.0.0 из Python API удалены тренеры
# (проверено: ImportError trainers / отсутствие Tokenizer.train).
import json
import os

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]  # <PAD>=0, <BOS>=1, <EOS>=2, <UNK>=3


def train_bpe(input_paths, output_dir, vocab_size):
    """Обучение BPE-токенизатора на списка train-файлов.

    Сохраняет в output_dir:
      tokenizer.json      — сериализованный токенизатор (формат HF)
      tokenizer_config.json — метаданные (vocab_size, спец-токены)
    """
    assert vocab_size > 300, "vocab_size должен превышать 256 (byte alphabet) + спец-токены"
    os.makedirs(output_dir, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token="<UNK>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,          # отсекаем уникальные опечатки/шум
        special_tokens=SPECIAL_TOKENS,  # получают id 0..3
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # все 256 байт в словаре
        show_progress=False,
    )
    tokenizer.train(input_paths, trainer)

    tokenizer_path = os.path.join(output_dir, "tokenizer.json")
    tokenizer.save(tokenizer_path)

    config = {
        "vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": SPECIAL_TOKENS,
        "pad_token": "<PAD>",
        "bos_token": "<BOS>",
        "eos_token": "<EOS>",
        "unk_token": "<UNK>",
        "model": "BPE",
        "pre_tokenizer": "ByteLevel",
    }
    with open(os.path.join(output_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    return tokenizer


def load_tokenizer(tokenizer_dir):
    """Загрузка токенизатора + метаданных из директории."""
    with open(os.path.join(tokenizer_dir, "tokenizer_config.json"), encoding="utf-8") as f:
        config = json.load(f)
    tokenizer = Tokenizer.from_file(os.path.join(tokenizer_dir, "tokenizer.json"))
    return tokenizer, config


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Обучение BPE-токенизатора")
    parser.add_argument("--train_file", required=True, help="train-файл (построчный корпус)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--vocab_size", type=int, default=8192)
    args = parser.parse_args()

    tok = train_bpe([args.train_file], args.output_dir, args.vocab_size)
    print(f"Токенизатор обучен: vocab_size={tok.get_vocab_size()}, сохранён в {args.output_dir}")
