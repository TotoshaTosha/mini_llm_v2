"""Датасет поверх непрерывного потока токенов.

train_ids.npy / val_ids.npy — uint16 массивы идентификаторов.
Истории склеены с <BOS> ... <EOS> рамкой, поэтому модель видит границы текстов.
"""
import numpy as np
import torch
from torch.utils.data import Dataset


class PackedTokenDataset(Dataset):
    """Окна длины seq_len из потока; targets = вход, сдвинутый на 1 (next-token prediction).

    Окно i занимает позиции [i*seq_len, (i+1)*seq_len] ВКЛЮЧИТЕЛЬНО (seq_len+1 токен):
    x = токены[i*seq_len : (i+1)*seq_len],  y = токены[i*seq_len+1 : (i+1)*seq_len+1].
    Соседние окна не перекрываются, и потерь на границах нет: последний target
    окна i равен первому token окна i+1.
    """

    def __init__(self, ids_path, seq_len):
        self.ids = np.load(str(ids_path), mmap_mode="r")
        self.seq_len = seq_len
        if len(self.ids) < seq_len + 1:
            raise ValueError(f"поток токенов слишком короткий: {len(self.ids)} < seq_len+1={seq_len + 1}")
        self.n_windows = (len(self.ids) - 1) // seq_len

    def __len__(self):
        return self.n_windows

    def __getitem__(self, i):
        start = i * self.seq_len
        chunk = np.asarray(self.ids[start : start + self.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y
