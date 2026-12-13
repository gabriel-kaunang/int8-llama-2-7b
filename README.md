# Llama 2 7B INT8 ONNX

Had this for a while, now gonna push it.

Exports Llama 2 7B as an INT8 ONNX graph and runs it with a small PyTorch backend and custom CUDA and Triton kernels.

## Setup

Authenticate with Hugging Face to access the Llama 2 checkpoint, then install the dependencies:

```bash
hf auth login
./setup.sh
```

## Export the INT8 model

This exports the Hugging Face checkpoint to `outputs/int8-onnx/`:

```bash
python export_onnx.py
```

The graph and external weights are saved here:

```text
outputs/int8-onnx/model.onnx
outputs/int8-onnx/weights.bin
```

To choose a different checkpoint or output directory:

```bash
python export_onnx.py --model meta-llama/Llama-2-7b-hf --output outputs/int8-onnx
```

## Run

Give the runner a JSONL file with one `prompt` field per line:

```bash
python run.py --input prompts.jsonl --batch-size 16 --tokens 64
```

It writes generated text as JSONL to stdout and progress to stderr. You can also pipe JSONL through stdin. If a batch runs out of GPU memory, it retries smaller batches and skips only prompts that still do not fit individually.

## Benchmark

Run the same 256 HellaSwag validation contexts at batch sizes 16, 32, and 64:

```bash
python benchmark.py > outputs/benchmark-results.csv
```

The benchmark generates up to 16 tokens for each context and reports elapsed time, examples per second, and generated tokens per second. This is a generation throughput benchmark; it does not score the HellaSwag answer choices.

Measured on a Quadro RTX 6000 after one warm-up pass per batch size:

| Batch size | Examples | Time (s) | Examples/s | Tokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 256 | 24.639 | 10.390 | 165.712 |
| 32 | 256 | 13.072 | 19.584 | 312.352 |
| 64 | 256 | 8.532 | 30.005 | 478.559 |

TODO: Performance can be better, improve later
