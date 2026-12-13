"""Measure clean INT8 generation on 256 HellaSwag validation contexts."""
import argparse
import gc
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

from run import BatchedEngine, MODEL_PATH, generate_batch, load_tokenizer

DATASET = "Rowan/hellaswag"
DATA_FILE = "data/validation-00000-of-00001.parquet"
BATCH_SIZES = (16, 32, 64)
EXAMPLES = 256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--tokens", type=int, default=16, help="maximum new tokens per example")
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")

    print("Loading HellaSwag validation examples...", file=sys.stderr, flush=True)
    path = hf_hub_download(repo_id=DATASET, repo_type="dataset", filename=DATA_FILE)
    contexts = pq.read_table(path, columns=["ctx"]).column("ctx").slice(0, EXAMPLES).to_pylist()
    if len(contexts) != EXAMPLES or any(not x for x in contexts):
        raise ValueError(f"Expected {EXAMPLES} nonempty HellaSwag contexts")
    tokenizer = load_tokenizer()
    sequences = tokenizer([f"[INST] Continue this passage naturally:\n\n{ctx.strip()} [/INST]"
                           for ctx in contexts]).input_ids
    print("Loading INT8 model...", file=sys.stderr, flush=True)
    engine = BatchedEngine(args.model)
    print("batch_size,examples,generated_tokens,seconds,examples_per_second,tokens_per_second", flush=True)

    for batch_size in BATCH_SIZES:
        produced = 0
        try:
            warmup = sequences[:batch_size]
            generate_batch(engine, tokenizer, warmup, args.tokens)
            torch.cuda.synchronize(engine.device)
            started = time.perf_counter()
            for offset in range(0, EXAMPLES, batch_size):
                batch = sequences[offset:offset + batch_size]
                output = generate_batch(engine, tokenizer, batch, args.tokens)
                produced += sum(len(row) for row in output)
                print(f"Batch {batch_size}: {offset + len(batch)}/{EXAMPLES} examples",
                      file=sys.stderr, flush=True)
            torch.cuda.synchronize(engine.device)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            print(f"Batch size {batch_size} ran out of GPU memory", file=sys.stderr, flush=True)
            continue
        seconds = time.perf_counter() - started
        print(f"{batch_size},{EXAMPLES},{produced},{seconds:.3f},"
              f"{EXAMPLES / seconds:.3f},{produced / seconds:.3f}", flush=True)


if __name__ == "__main__":
    main()
