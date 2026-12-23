#!/usr/bin/env python3
"""
Скрипт для запуска экспериментов (загрузка конфигов и обучение).
Можно расширять для параллельного запуска нескольких конфигов.
"""
import os
import sys
import yaml
from pathlib import Path


# Добавляем src в путь для импортов
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training.train import train as run_training


def load_config_yaml(path: str) -> dict:
    """Загрузка конфига из YAML."""
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def save_config_to_checkpoints(config: dict, checkpoint_dir: str = "checkpoints"):
    """Сохранение конфига в checkpoints/config.yaml."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    config["experiment"]["config_save_path"] = f"{checkpoint_dir}/config.yaml"
    
    with open(f"{checkpoint_dir}/config.yaml", 'w') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    
    print(f"Конфиг сохранён в {checkpoint_dir}/config.yaml")


def run_experiment(config_path: str):
    """
    Запуск одного эксперимента по конфиг-файлу.
    
    Args:
        config_path: путь к YAML конфигу
    """
    print(f"\n{'='*60}")
    print(f"Запуск эксперимента из {config_path}")
    print(f"{'='*60}\n")
    
    # Загрузка конфига
    config = load_config_yaml(config_path)
    
    # Сохранение конфига в checkpoints
    save_config_to_checkpoints(config)
    
    # Обучение
    train(config_path=config_path)


def main():
    """Основная функция."""
    parser_args = [
        "--config", 
        "configs/base_config.yaml"
    ]
    
    config_path = parser_args[1]
    if not os.path.exists(config_path):
        print(f"Ошибка: конфиг {config_path} не найден!")
        sys.exit(1)
    
    run_experiment(config_path)


if __name__ == "__main__":
    main()