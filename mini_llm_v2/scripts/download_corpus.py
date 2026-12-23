"""Скачивание исходного корпуса TinyStories (raw, без обработки).

Источник: https://huggingface.co/datasets/roneneldan/TinyStories
Лицензия: CDLA-Sharing-1.0

Скачивается ПЕРВЫЙ префикс файла TinyStories-train.txt через Range-запрос
(полный файл ~1.9 ГБ; для маленькой модели достаточно префикса).
Файл сохраняется как есть — исходные данные отделены от обработанных.
"""
import argparse
import hashlib
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
LICENSE = "CDLA-Sharing-1.0"
CITATION = (
    "Eldan R., Li Y. TinyStories: How Small Can Language Models Be and Still Speak "
    "Coherent English? arXiv:2305.07759, 2023."
)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4_000_000), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/raw")
    ap.add_argument("--max-bytes", type=int, default=160_000_000, help="размер префикса в байтах")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"TinyStories-train.first{args.max_bytes // 1_000_000}MB.txt"

    if out_file.exists() and out_file.stat().st_size >= args.max_bytes:
        print(f"[skip] файл уже скачан: {out_file} ({out_file.stat().st_size / 1e6:.1f} MB)")
    else:
        req = urllib.request.Request(
            URL,
            headers={"User-Agent": "mini-llm-v2/0.1", "Range": f"bytes=0-{args.max_bytes - 1}"},
        )
        total = 0
        with urllib.request.urlopen(req, timeout=120) as r, open(out_file, "wb") as f:
            status = getattr(r, "status", 200)
            print(f"HTTP {status}, скачивание {URL}")
            while True:
                chunk = r.read(1_000_000)
                if not chunk:
                    break
                if total + len(chunk) > args.max_bytes:
                    chunk = chunk[: args.max_bytes - total]
                f.write(chunk)
                total += len(chunk)
                if total % (10_000_000) < len(chunk):
                    print(f"  скачано {total / 1e6:.0f} MB", flush=True)
                if total >= args.max_bytes:
                    break
        print(f"скачано {total} байт -> {out_file}")
        if total < args.max_bytes:
            print(f"[warn] получили меньше запрошенного ({total} < {args.max_bytes})")

    digest = sha256_of(out_file)
    src_md = out_dir / "DATA_SOURCE.md"
    src_md.write_text(
        f"# Источник данных (raw, без обработки)\n\n"
        f"- Датасет: TinyStories (roneneldan/TinyStories)\n"
        f"- URL: {URL}\n"
        f"- Лицензия: {LICENSE} — https://cdn.curated.dev/licences/CDLA-Sharing-1.0.md\n"
        f"- Цитирование: {CITATION}\n"
        f"- Скачано: {datetime.now(timezone.utc).isoformat()}\n"
        f"- Скачан префикс: первые {args.max_bytes / 1e6:.0f} МБ файла (Range-запрос)\n"
        f"- Файл: {out_file.name} ({out_file.stat().st_size} байт)\n"
        f"- SHA-256: `{digest}`\n\n"
        f"Файл хранится в исходном виде. Очистка/дедуп/split — в data/processed/ (см. prepare_corpus.py).\n",
        encoding="utf-8",
    )
    print(f"источник зафиксирован: {src_md}")


if __name__ == "__main__":
    main()
