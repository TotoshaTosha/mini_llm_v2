"""
Загрузка и подготовка данных для обучения модели.
"""
import os


def load_text_files(paths):
    """Загрузка текстовых данных из файлов."""
    texts = []
    for path in paths:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                texts.append(line.strip())
    return texts


def create_batches(texts, batch_size, tokenizer):
    """Создание батчей из текстов."""
    batches = []
    indices = list(range(len(texts)))
    
    for i in range(0, len(indices), batch_size):
        batch_indices = indices[i:i+batch_size]
        batch_texts = [texts[idx] for idx in batch_indices]
        
        # Кодирование в индексы
        batch_encoded = []
        for text in batch_texts:
            encoded = tokenizer.encode(text)
            # Добавляем BOS и EOS токены
            if len(encoded) == 0:
                encoded = [tokenizer.word2idx["<BOS>"], tokenizer.word2idx["<EOS>"]]
            else:
                encoded = [tokenizer.word2idx["<BOS>"]] + encoded + [tokenizer.word2idx["<EOS>"]]
            # Truncate если нужно
            if len(encoded) > tokenizer.max_seq_length:
                encoded = encoded[:tokenizer.max_seq_length]
            
            batch_encoded.append(encoded)
        
        batches.append(batch_encoded)
    
    return batches


if __name__ == "__main__":
    # Пример использования
    import json
    with open("checkpoints/tokenizer.json", 'r') as f:
        tok_data = json.load(f)
    from src.tokenizer.simple_tokenizer import SimpleTokenizer
    tok = SimpleTokenizer()
    tok.word2idx = tok_data["word2idx"]
    tok.idx2word = tok_data["idx2word"]
    
    texts = ["hello world", "this is a test"]
    batches = create_batches(texts, 2, tok)
    print(f"Батчей: {len(batches)}")