"""
Базовая модель для генерации текста (LSTM-based).
Это простой пример архитектуры, который можно расширять.
"""
import torch
import torch.nn as nn


class SimpleLLM(nn.Module):
    """
    Простая языковая модель на базе LSTM:
    - Embedding layer (токены -> векторы)
    - Stack of LSTM layers
    - Output linear layer (предсказание следующего токена)
    
    Для начала обучения подойдет простая модель, потом можно
    заменить на Transformer или более сложные архитектуры.
    """
    
    def __init__(self, vocab_size, embedding_dim, num_layers=2, 
                 hidden_dim=128, pad_idx=0):
        super().__init__()
        
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size + 1,  # +1 для padding token
            embedding_dim=embedding_dim,
            padding_idx=pad_idx
        )
        
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0
        )
        
        self.output_layer = nn.Linear(hidden_dim, vocab_size + 1)
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
    
    def forward(self, x, hidden=None):
        """
        Args:
            x: (batch_size, seq_len) индексы токенов
        
        Returns:
            output: (batch_size, seq_len, vocab_size + 1) logits
            hidden: скрытое состояние LSTM (для генерации)
        """
        # Embedding
        embedded = self.embedding(x)  # (batch, seq_len, emb_dim)
        
        # LSTM
        lstm_out, hidden = self.lstm(embedded, hidden)
        # lstm_out: (batch, seq_len, hidden_dim)
        
        # Output logits
        output = self.output_layer(lstm_out)  # (batch, seq_len, vocab + 1)
        
        return output, hidden
    
    def init_hidden(self, batch_size, device):
        """Инициализация скрытых состояний LSTM."""
        weight = next(self.parameters())
        return (
            torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=weight.device),
            torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=weight.device)
        )


# Простая функция для создания модели и сохранения
def create_and_save_model(config, model_dir="checkpoints"):
    """
    Создание модели на основе конфигурации.
    
    Args:
        config: словарь с параметрами (из YAML конфига)
        model_dir: директория для сохранения
    """
    vocab_size = config["tokenizer"]["vocab_size"]
    embedding_dim = config["model"]["embedding_dim"]
    num_layers = config["model"]["num_layers"]
    
    model = SimpleLLM(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        num_layers=num_layers,
        hidden_dim=config["model"].get("hidden_dim", 128)
    )
    
    # Сохранение модели
    os.makedirs(model_dir, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": config,
        "vocab_size": vocab_size
    }, f"{model_dir}/model.pt")
    
    print(f"Модель создана и сохранена в {model_dir}/model.pt")
    return model


if __name__ == "__main__":
    # Пример создания модели
    config = {
        "tokenizer": {"vocab_size": 1000},
        "model": {
            "embedding_dim": 128,
            "num_layers": 2,
            "hidden_dim": 128
        }
    }
    model = create_and_save_model(config)
    print("Пример модели успешно создан!")