"""Общие утилиты post-training: GradScaler-стратегия и мониторинг шагов оптимизатора.

Перенос из smoke-теста (SMOKE_TEST_REPORT.md п. 9.1):
- дефолтный init_scale=65536 GradScaler вызывает переполнение fp16 в цепочке
  активационных градиентов -> found_inf -> scaler.step ПРОПУСКАЕТ обновление
  (за 2 шага scale не успевает адаптироваться; дефолтный scaler восстановился
  только к шагу 4 из 10 в эксперименте EXP4);
- init_scale=1024 даёт запас ~8x над наблюдаемыми градиентами и сохраняет
  защиту GradScaler от inf/nan-шагов;
- model.zero_grad() вызывается ПОСЛЕ optimizer.step(), поэтому проверка
  градиентов после train() вакуумна — контроль делается в колбэке до zero_grad.
"""
import json
from pathlib import Path

import torch
from transformers.trainer_callback import TrainerCallback

SCALER_INIT_SCALE = 1024.0


def use_stable_scaler(trainer):
    """Снизить init scale GradScaler после создания Trainer, до train().

    Не создаёт второй GradScaler — патчит существующий scaler Accelerate
    (Trainer создаёт Accelerator в __init__ при fp16=True).
    Совместимость: accelerate 1.16 хранит torch.amp.GradScaler в
    accelerator.scaler; torch 2.6 создаёт _scale лениво из _init_scale.
    """
    scaler = trainer.accelerator.scaler
    if scaler is not None and getattr(scaler, "_enabled", False):
        scaler._init_scale = SCALER_INIT_SCALE
        return True
    return False


class StepDiag(TrainerCallback):
    """Мониторинг шагов оптимизатора: применённые/пропущенные, конечность loss и
    градиентов ДО zero_grad, текущий scale GradScaler.

    События логируются в указанный файл (JSONL) и в stdout при пропусках.
    """

    def __init__(self, trainer, log_path=None):
        self.trainer = trainer
        self.steps_total = 0
        self.steps_skipped = 0
        self.grads_finite_prezero = True
        self.n_grad_tensors = 0
        self.loss_finite = True
        self.log_path = log_path
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("", encoding="utf-8")

    def _log(self, rec):
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def on_step_begin(self, args, state, control, **kw):
        self._step_loss_finite = True

    def on_pre_optimizer_step(self, args, state, control, **kw):
        n, finite = 0, True
        for p in self.trainer.model.parameters():
            if p.requires_grad and p.grad is not None:
                n += 1
                if not torch.isfinite(p.grad).all():
                    finite = False
        self.n_grad_tensors = n
        self.grads_finite_prezero = self.grads_finite_prezero and finite
        self._last_grads_finite = finite

    def on_step_end(self, args, state, control, **kw):
        self.steps_total += 1
        skipped = bool(self.trainer.accelerator.optimizer_step_was_skipped)
        if skipped:
            self.steps_skipped += 1
            print(f"[StepDiag] ВНИМАНИЕ: шаг {state.global_step} ПРОПУЩЕН GradScaler "
                  f"(inf/nan в градиентах) — параметры не обновлены", flush=True)
        scaler = self.trainer.accelerator.scaler
        scale = scaler.get_scale() if scaler is not None and getattr(scaler, "_enabled", False) else None
        rec = {"step": state.global_step, "skipped": skipped, "scale": scale,
               "grads_finite": getattr(self, "_last_grads_finite", None),
               "n_grad_tensors": self.n_grad_tensors}
        self._log(rec)

    # сводка для метаданных прогона
    def summary(self):
        return {"steps_total": self.steps_total, "steps_skipped": self.steps_skipped,
                "steps_applied": self.steps_total - self.steps_skipped,
                "grads_finite_all_steps": self.grads_finite_prezero,
                "grad_tensors_per_step": self.n_grad_tensors}
