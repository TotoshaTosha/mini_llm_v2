"""
Скрипт обучения модели.
Поддерживает загрузку конфигурации из YAML, логирование и сохранение checkpoint'ов.
"""
import os
import argparse
import yaml
import torch
import torch.nn as nn
from tqdm import tqdm
from src.model.simple_llm import SimpleLLM
from src.tokenizer.simple_tokenizer import SimpleTokenizer
from src.data_pipeline.data_loader import load_text_files, create_batches


def load_config(config_path="configs/base_config.yaml"):
    """Загрузка конфигурации из YAML."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


class SimpleTrainer:
    """Простой трэнер для обучения модели."""
    
    def __init__(self, model, tokenizer, train_loader, val_loader, config):
        self.model = model
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # Устройства
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        model.to(device)
        
        # Оптимизатор и loss
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["training"]["learning_rate"],
            weight_decay=config["training"].get("weight_decay", 0.01)
        )
        self.criterion = nn.CrossEntropyLoss()
    
    def train_epoch(self):
        """Обучение на одну эпоху."""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        for batch in pbar:
            x = torch.LongTensor(batch[0]).to(self.device)
            y = torch.LongTensor(batch[1]).to(self.device)
            
            # Forward
            outputs, _ = self.model(x)  # (batch, seq_len, vocab + 1)
            
            # Изменение размера для cross entropy: (batch * seq_len, vocab + 1)
            batch_size, seq_len, vocab_size = outputs.shape
            output_flat = outputs.view(-1, vocab_size)
            target_flat = y.view(-1).long()
            
            # Loss
            loss = self.criterion(output_flat, target_flat)
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            
            # Градиентное обрезание (gradient clipping)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 
                                           self.config["training"].get("max_grad_norm", 1.0))
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate(self):
        """Оценка модели на валидационных данных."""
        self.model.eval()
        total_loss = 0
        with torch.no_grad():
            for batch in self.val_loader:
                x = torch.LongTensor(batch[0]).to(self.device)
                y = torch.LongTensor(batch[1]).to(self.device)
                
                outputs, _ = self.model(x)
                batch_size, seq_len, vocab_size = outputs.shape
                output_flat = outputs.view(-1, vocab_size)
                target_flat = y.view(-1).long()
                
                loss = self.criterion(output_flat, target_flat)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader.dataset)
        return avg_loss
    
    def save_checkpoint(self, epoch, checkpoint_dir="checkpoints"):
        """Сохранение checkpoint модели."""
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
        }
        
        # Имя файла с датой
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"{checkpoint_dir}/checkpoint_epoch_{epoch}_{timestamp}.pt"
        torch.save(checkpoint, path)
        
        print(f"Checkpoint сохранён в {path}")


def train(config_path="configs/base_config.yaml"):
    """Функция обучения."""
    
    # Загрузка конфига
    config = load_config(config_path)
    
    # Загрузка данных
    train_texts = load_text_files([config["data_pipeline"]["train_file"]])
    val_texts = load_text_files([config["data_pipeline"]["val_file"]])
    
    print(f"Загружено обучающих примеров: {len(train_texts)}")
    print(f"Загружено валидационных примеров: {len(val_texts)}")
    
    # Создание токенизатора и модели
    tokenizer = SimpleTokenizer(
        vocab_size=config["tokenizer"]["vocab_size"],
        max_seq_length=config["tokenizer"]["max_sequence_length"]
    )
    
    model = SimpleLLM(
        vocab_size=config["tokenizer"]["vocab_size"],
        embedding_dim=config["model"]["embedding_dim"],
        num_layers=config["model"]["num_layers"],
        hidden_dim=config["model"].get("hidden_dim", 128)
    )
    
    # Создание датaloaders
    batch_size = config["training"]["batch_size"]
    train_loader = create_batches(train_texts, batch_size, tokenizer)
    val_loader = create_batches(val_texts, batch_size, tokenizer)
    
    print(f"Размер обучающего батча: {len(train_loader)}")
    print(f"Размер валидационного батча: {len(val_loader)}")
    
    # Создание трэнера
    trainer = SimpleTrainer(model, tokenizer, train_loader, val_loader, config)
    
    # Обучение
    num_epochs = config["training"]["num_epochs"]
    for epoch in range(1, num_epochs + 1):
        print(f"\n{'='*20} Эпоха {epoch}/{num_epochs} {'='*20}")
        
        train_loss = trainer.train_epoch()
        val_loss = trainer.validate()
        
        print(f"Train loss: {train_loss:.4f}")
        print(f"Val loss: {val_loss:.4f}")
        
        # Сохранение checkpoint (если нужно)
        if config["experiment"]["save_checkpoints"] and epoch in config["experiment"]["checkpoint_interval_epochs"]:
            trainer.save_checkpoint(epoch)


if __name__ == "__main__":
    # Основной вход для запуска скрипта обучения
    parser = argparse.ArgumentParser(description="Обучение простой языковой модели")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/base_config.yaml",
        help="Путь к конфигурации (по умолчанию: configs/base_config.yaml)"
    )
    args = parser.parse_args()
    
    train(args.config)