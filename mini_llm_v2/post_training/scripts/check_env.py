"""Гейт окружения post-training (шаг 1 плана).

Проверяет: HF_HOME, диск E:, версии стека в venv, CUDA/VRAM, импорты TRL/PEFT.
Запуск (venv): post_training/.venv/Scripts/python post_training/scripts/check_env.py
"""
import os
import shutil
import sys

os.environ["HF_HOME"] = r"E:/ai_project/.hf_cache"  # ДО импортов transformers/hf_hub
os.environ["USE_HUB_KERNELS"] = "0"  # liger-ядра требуют triton (нет на Windows) → чистый torch

FAIL = []


def req(cond, msg):
    print(("  OK  " if cond else "  FAIL") + " " + msg)
    if not cond:
        FAIL.append(msg)


print("== check_env ==")
print("python:", sys.version.split()[0], "| executable:", sys.executable)

free_gb = shutil.disk_usage("E:/").free / 2**30
req(free_gb >= 10, f"свободно на E: {free_gb:.1f} GiB (>=10)")

req(os.environ.get("HF_HOME") == r"E:/ai_project/.hf_cache",
    f"HF_HOME = {os.environ.get('HF_HOME')}")

import torch  # noqa: E402
req(torch.__version__ == "2.6.0+cu124", f"torch {torch.__version__} (унаследован из pre-training)")
req(torch.cuda.is_available(), "CUDA доступна")
free_vram = torch.cuda.mem_get_info(0)[0] / 2**30
req(free_vram >= 5, f"VRAM свободно {free_vram:.2f} GiB (>=5)")

import transformers, peft, trl, datasets, accelerate  # noqa: E402
versions = {"transformers": transformers.__version__, "peft": peft.__version__,
            "trl": trl.__version__, "datasets": datasets.__version__,
            "accelerate": accelerate.__version__}
req(transformers.__version__.startswith("5."), f"transformers {versions['transformers']} (5.x)")
req(trl.__version__.startswith("1."), f"trl {versions['trl']} (1.x)")
req(peft.__version__.startswith("0.22"), f"peft {versions['peft']} (0.22.x)")
print("  версии:", versions)
req(".venv" in transformers.__file__, "transformers установлен в venv (не в system)")
req(".venv" not in torch.__file__, "torch взят из pre-training окружения (system-site)")

from trl import SFTTrainer, SFTConfig, DPOTrainer, DPOConfig  # noqa: E402,F401
req(True, "экспорты TRL: SFTTrainer/SFTConfig/DPOTrainer/DPOConfig")

if FAIL:
    print("GATE: НЕ ПРОЙДЕН:", FAIL)
    sys.exit(1)
print("GATE: пройден")
