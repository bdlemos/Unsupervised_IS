"""Benchmark wall-clock time to extract jina-embeddings-v5-text-small (256-d, clustering) on RTX 4090.

Measures full-dataset encoding time for the 8 controlled datasets on the same GPU used for
ModernBERT fine-tuning, so RQ3 can report end-to-end cost both with and without embedding extraction.
Since each document is encoded independently once per dataset (and 90% of documents are in each
10-fold training split), per-fold amortized extraction time is reported alongside full-dataset time.

Usage (inside the GPU container):
    python3 scripts/bench_jina_v5_time.py \
        --datasets-dir /workspace/Unsupervised_IS/datasets \
        --out-csv /workspace/Unsupervised_IS/results/exp-g5-highrates/jina_v5_timing.csv
"""
import argparse
import csv
import os
import socket
import time
from pathlib import Path

DEFAULT_DATASETS = ["yelp_reviews", "trec", "webkb", "mpqa", "sst1", "reuters90", "ohsumed", "20ng"]


def load_texts(dataset_dir: Path) -> list[str]:
    with open(dataset_dir / "texts.txt", encoding="utf-8", errors="replace") as fh:
        return [line.rstrip("\n") for line in fh]


def main() -> int:
    ap = argparse.ArgumentParser(description="Time Jina-v5 embedding extraction on the 8 controlled datasets.")
    ap.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    ap.add_argument("--datasets-dir", default="/workspace/Unsupervised_IS/datasets")
    ap.add_argument("--out-csv", default="/workspace/Unsupervised_IS/results/exp-g5-highrates/jina_v5_timing.csv")
    ap.add_argument("--model", default="jinaai/jina-embeddings-v5-text-small")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--truncate-dim", type=int, default=256)
    args = ap.parse_args()

    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    host = socket.gethostname()

    t_load0 = time.perf_counter()
    model = SentenceTransformer(
        args.model,
        trust_remote_code=True,
        device=device,
        truncate_dim=args.truncate_dim,
    )
    model.max_seq_length = args.max_len
    # Warmup pass so CUDA kernels / compilation don't bias the first dataset
    _ = model.encode(["warmup document for timing"] * 4, task="clustering", batch_size=4, show_progress_bar=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for ds in datasets:
        texts = load_texts(Path(args.datasets_dir) / ds)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model.encode(
            texts,
            task="clustering",
            batch_size=args.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        # 10-fold CV: each fold's training set is 90% of |D|
        train_fold_s = 0.9 * elapsed
        row = {
            "dataset": ds,
            "n_docs": len(texts),
            "full_dataset_s": round(elapsed, 3),
            "train_fold_est_s": round(train_fold_s, 3),
            "docs_per_s": round(len(texts) / elapsed, 1),
            "model_load_s": round(load_s, 3),
            "machine": host,
            "gpu": gpu_name,
        }
        rows.append(row)
        print(f"{ds:14s} | n={len(texts):6d} | full={elapsed:6.2f}s | 90%-fold={train_fold_s:6.2f}s | {row['docs_per_s']:6.1f} docs/s")

    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out_path} ({len(rows)} datasets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
