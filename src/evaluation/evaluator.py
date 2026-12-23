"""
Модуль для оценки модели на различных метриках.
"""
import torch
import torch.nn as nn


class Evaluator:
    """Оценка модели на валидационных данных."""
    
    def __init__(self, model, tokenizer, device=None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(self.device)
    
    def evaluate(self, data_loader):
        """
        Оценка модели на заданных данных.
        
        Args:
            data_loader: список батчей (каждый батч - это два списка индексов)
        
        Returns:
            dict с метриками: loss, perplexity
        """
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in data_loader:
                x = torch.LongTensor(batch[0]).to(self.device)
                y = torch.LongTensor(batch[1]).to(self.device)
                
                outputs, _ = self.model(x)
                batch_size, seq_len, vocab_size = outputs.shape
                output_flat = outputs.view(-1, vocab_size)
                target_flat = y.view(-1).long()
                
                loss = nn.CrossEntropyLoss()(output_flat, target_flat)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(data_loader)
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        return {
            "loss": avg_loss,
            "perplexity": perplexity
        }


def generate_text(model, tokenizer, start_prompt, max_length=50):
    """
    Генерация текста по промпту (простая реализация).
    
    Args:
        model: обученная модель
        tokenizer: токенизатор
        start_prompt: начальный текст для генерации
        max_length: максимальная длина сгенерированного текста
        
    Returns:
        string: сгенерированный текст
    """
    model.eval()
    
    # Кодировка промпта
    tokens = tokenizer.encode(start_prompt)
    
    if len(tokens) == 0:
        tokens = [tokenizer.word2idx["<BOS>"]]
    
    # Добавление BOS и EOS токенов
    tokens = [tokenizer.word2idx["<BOS>"]] + tokens
    
    if len(tokens) > tokenizer.max_seq_length:
        tokens = tokens[:tokenizer.max_seq_length]
    
    # Инициализация скрытых состояний
    model.init_hidden(1, next(model.parameters()).device)
    
    generated_tokens = list(tokens)
    hidden = model.init_hidden(1, next(model.parameters()).device)
    
    for _ in range(max_length):
        x = torch.LongTensor([tokens[-tokenizer.max_seq_length+2:]]).to(next(model.parameters()).device)
        
        if x.shape[0] == 0 or len(tokens[-tokenizer.max_seq_length:]) < tokenizer.max_seq_length - 1:
            break
        
        outputs, hidden = model(x, hidden)
        
        # Берём предсказание для последнего токена
        last_token = outputs[:, -1, :]  # (1, vocab_size + 1)
        predicted_idx = torch.argmax(last_token, dim=1).item()
        
        generated_tokens.append(predicted_idx)
        tokens = generated_tokens[-tokenizer.max_seq_length:]
        
        if predicted_idx == tokenizer.word2idx["<EOS>"]:
            break
    
    # Декодирование результата
    text = tokenizer.decode(generated_tokens)
    return text


if __name__ == "__main__":
    print("Модуль evaluator загружен. Используйте Evaluator и функции генерации.")