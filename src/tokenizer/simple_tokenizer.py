"""
Простой токенизатор на базе словаря (без BPE/WordPiece).
word -> index, index -> word
"""
import json
import os


class SimpleTokenizer:
    def __init__(self, vocab_size=1000, max_seq_length=512,
                 pad_token="<PAD>", bos_token="<BOS>",
                 eos_token="<EOS>", unk_token="<UNK>"):
        self.vocab_size = vocab_size
        self.max_seq_length = max_seq_length

        # Сохранение токенов в словаре
        self.word2idx = {"<PAD>": 0, "<BOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.idx2word = {0: "<PAD>", 1: "<BOS>", 2: "<EOS>", 3: "<UNK>"}

        # Добавим остальные слова в словарь
        special_tokens = [pad_token, bos_token, eos_token, unk_token]
        idx = len(self.word2idx)
        for i, token in enumerate(special_tokens):
            if token not in self.word2idx:
                self.word2idx[token] = idx
                self.idx2word[idx] = token
                idx += 1

    def build_vocab_from_texts(self, texts):
        """Создание словаря из обучающих текстов."""
        word_freqs = {}
        for text in texts:
            words = self._preprocess(text)
            for w in words:
                word_freqs[w] = word_freqs.get(w, 0) + 1

        # Сортируем по частоте и берём top vocab_size (исключая special tokens)
        sorted_words = [w for w, _ in sorted(word_freqs.items(), key=lambda x: -x[1])]
        self.word2idx.update({w: i + len(self.word2idx) for i, w in enumerate(sorted_words[:self.vocab_size])})
        self.idx2word = {i: w for w, i in self.word2idx.items()}

    def _preprocess(self, text):
        """Простая предобработка текста."""
        text = text.lower().strip()
        # Разбиваем по пробелам и символу препинания
        words = []
        for char in text:
            if char.isalnum():
                words.append(char)
            else:
                words.append(" ")
        return " ".join(words).split()

    def encode(self, text):
        """Кодирование текста в список индексов."""
        tokens = self._preprocess(text)
        encoded = [self.word2idx.get(t, self.word2idx["<UNK>"]) for t in tokens]
        return encoded

    def decode(self, indices):
        """Декодирование списка индексов в текст."""
        words = [self.idx2word.get(i, "<UNK>") for i in indices]
        return " ".join(words)

    def get_vocab_size(self):
        return len(self.word2idx)

    def save(self, path):
        """Сохранение токенизатора в JSON."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                "word2idx": self.word2idx,
                "idx2word": self.idx2word,
                "vocab_size": self.get_vocab_size(),
                "max_seq_length": self.max_seq_length
            }, f, ensure_ascii=False)

    def load(self, path):
        """Загрузка токенизатора из JSON."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.word2idx = data["word2idx"]
        self.idx2word = data["idx2word"]
        self.vocab_size = data["vocab_size"]
        self.max_seq_length = data["max_seq_length"]

    def __len__(self):
        return len(self.word2idx)


# Функция для создания токенизатора и сохранения
def create_tokenizer_and_save(texts, output_path, vocab_size=1000, max_seq_length=512):
    tok = SimpleTokenizer(vocab_size=vocab_size, max_seq_length=max_seq_length)
    tok.build_vocab_from_texts(texts)
    tok.save(output_path)
    return tok


if __name__ == "__main__":
    # Пример использования
    texts = ["hello world", "this is a test", "pytorch is awesome"]
    tok = create_tokenizer_and_save(texts, "checkpoints/tokenizer.json")
    print("Токенизатор создан!")
    print(f"Размер словаря: {len(tok)}")
    print(f"Пример encode('hello world'): {tok.encode('hello world')}")