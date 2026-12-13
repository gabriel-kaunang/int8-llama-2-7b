"""Clean INT8 Llama 2 inference using the exported ONNX graph."""
import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto as T, helper as h, numpy_helper
from transformers import AutoTokenizer

from int8_kernels import bmm, decode_gemv, quantize_rows, requant

BASE = Path(__file__).resolve().parent
MODEL = "meta-llama/Llama-2-7b-hf"
MODEL_PATH = BASE / "outputs" / "int8-onnx" / "model.onnx"
DOMAIN = "research.llama"


def fuse_requant(nodes):
    """Lower single-use rescale/quantize and rescale/SiLU-mul/quantize chains."""
    producer = {out: n for n in nodes for out in n.output}
    uses = Counter(key for n in nodes for key in n.input)
    skip = set()
    replacements = {}
    for node in nodes:
        if node.op_type != "QuantizeRows":
            continue
        key = node.input[0]
        source = producer[key]
        if uses[key] != 1:
            continue
        if source.op_type == "Rescale":
            projections = [source]
        elif source.op_type == "SiLUMul":
            projections = [producer[k] for k in source.input]
            if any(p.op_type != "Rescale" or uses[p.output[0]] != 1 for p in projections):
                continue
        else:
            continue
        inputs = [k for proj in projections for k in proj.input]
        replacements[node.name] = h.make_node("FusedRequant", inputs, list(node.output),
                                              name=node.name, domain=DOMAIN)
        skip.update(p.name for p in projections)
        skip.add(source.name)
    return [replacements.get(n.name, n) for n in nodes if n.name not in skip]


class Engine:
    def __init__(self, path, device="cuda"):
        self.device = torch.device(device)
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")
        model = onnx.load(path, load_external_data=False)
        graph = model.graph
        self.nodes = fuse_requant(graph.node)
        self.dtypes = {v.name: v.type.tensor_type.elem_type for v in
                       [*graph.value_info, *graph.output]}
        self.weights = {}
        model_weights = graph.initializer
        print(f"Loading {len(model_weights)} model weight tensors...", file=sys.stderr, flush=True)
        load_started = time.perf_counter()
        report_every = max(1, len(model_weights) // 10)
        for index, w in enumerate(model_weights, 1):
            info = {p.key:p.value for p in w.external_data}
            mapped = (np.memmap(path.parent / info["location"], mode="c",
                                offset=int(info.get("offset", 0)), shape=tuple(w.dims),
                                dtype=h.tensor_dtype_to_np_dtype(w.data_type))
                      if info else numpy_helper.to_array(w).copy())
            self.weights[w.name] = torch.from_numpy(mapped).to(device)
            if index % report_every == 0 or index == len(model_weights):
                print(f"Loaded weight tensors: {index}/{len(model_weights)} "
                      f"({time.perf_counter() - load_started:.1f}s)",
                      file=sys.stderr, flush=True)
        # Store constant INT8 right operands in kernel-native [out, in] layout.
        transpose_nodes = [node for node in self.nodes
                           if node.op_type == "MatMulInteger" and node.input[1] in self.weights]
        print(f"Preparing {len(transpose_nodes)} INT8 weight layouts...", file=sys.stderr, flush=True)
        report_every = max(1, len(transpose_nodes) // 10)
        for index, node in enumerate(transpose_nodes, 1):
            if node.op_type == "MatMulInteger" and node.input[1] in self.weights:
                key = node.input[1]
                self.weights[key] = self.weights[key].T.contiguous()
            if index % report_every == 0 or index == len(transpose_nodes):
                print(f"Prepared INT8 weight layouts: {index}/{len(transpose_nodes)}",
                      file=sys.stderr, flush=True)
        self.uses = Counter(name for n in self.nodes for name in n.input)

    def execute(self, n, args):
        x = args[0]
        kind = n.op_type
        attr = {a.name:h.get_attribute_value(a) for a in n.attribute}
        if n.domain not in ("",DOMAIN):
            raise ValueError(n.domain)
        if kind == "MatMulInteger":
            w = args[1]
            if n.input[1] not in self.weights:
                return bmm(x,w)
            rows = x.reshape(-1,x.size(-1))
            if rows.size(0)==1:
                out = decode_gemv(rows,w)
            else:
                pad = (-rows.size(0)) % 32
                aligned = torch.nn.functional.pad(rows,(0,0,0,pad)) if pad else rows
                out = torch._int_mm(aligned,w.T)[:rows.size(0)]
            return out.reshape(*x.shape[:-1],-1)
        if kind == "MatMul":
            return x @ args[1]
        if kind == "Embedding":
            return torch.nn.functional.embedding(x,args[1])
        if kind == "QuantizeRows":
            return quantize_rows(x)
        if kind == "FusedRequant":
            def operands(acc, act, weight):
                return acc.flatten(0, 1), act.reshape(-1,1), weight
            second = operands(*args[3:]) if len(args) == 6 else None
            codes, scale = requant(operands(*args[:3]), second)
            return codes.reshape_as(x), scale.reshape(*x.shape[:-1],1)
        if kind == "Rescale":
            y = x.float()*args[1]*args[2]
            return y.half() if self.dtypes[n.output[0]]==T.FLOAT16 else y
        if kind == "RMSNorm":
            y=x.float()
            return (y*torch.rsqrt(y.square().mean(-1,keepdim=True)+attr["epsilon"])).half()*args[1]
        if kind == "SplitHeads":
            return x.reshape(*x.shape[:2],attr["heads"],-1).transpose(1,2)
        if kind == "HeadScale":
            return x.unsqueeze(1)
        if kind == "RoPE":
            y=(x*args[1]).half()
            phase=torch.outer(torch.arange(x.size(2),device=x.device).float(),args[2])
            phase=torch.cat((phase,phase),-1)
            left,right=y.chunk(2,-1)
            return y*phase.cos().half()+torch.cat((-right,left),-1)*phase.sin().half()
        if kind == "TransposeLast":
            return x.transpose(-1,-2)
        if kind == "CausalScores":
            scores=x.float()*args[1]*args[2].transpose(-1,-2)*attr["factor"]
            mask=torch.ones(x.shape[-2:],device=x.device,dtype=torch.bool).triu(1)
            return scores.masked_fill(mask,-torch.inf)
        if kind == "Softmax":
            return x.softmax(attr["axis"])
        if kind == "MergeContext":
            return (x.float()*args[1]).half().transpose(1,2).flatten(2)
        if kind == "Add":
            return x+args[1]
        if kind == "Mul":
            return x*args[1]
        if kind == "SiLUMul":
            return torch.nn.functional.silu(x)*args[1]
        if kind == "LastToken":
            return x[:,-1]
        raise ValueError(f"Unsupported node {n.name}: {kind}")


class BatchedEngine(Engine):
    @torch.inference_mode()
    def __call__(self, ids, attention_mask=None, cache=None):
        values = dict(self.weights, ids=ids.to(self.device))
        positions = None
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device, dtype=torch.bool)
            positions = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
            positions = positions[:, -ids.size(1):]
        uses = self.uses.copy()
        for node in self.nodes:
            args = [values[key] for key in node.input]
            result = self.execute(node, args, attention_mask, positions)
            values.update(zip(node.output, result if isinstance(result, tuple) else (result,), strict=True))
            if cache is not None and node.name.endswith((".k.post_rope", ".v.heads", ".v.scale_heads")):
                for key in node.output:
                    if key in cache:
                        values[key] = torch.cat((cache[key], values[key]), dim=-2)
                    cache[key] = values[key]
            for key in node.input:
                uses[key] -= 1
                if not uses[key]:
                    del values[key]
        return values["logits"]

    def execute(self, n, args, attention_mask=None, positions=None):
        x = args[0]
        if n.op_type == "RoPE":
            y = (x * args[1]).half()
            phase = (torch.outer(torch.arange(x.size(2), device=x.device).float(), args[2])
                     if positions is None else positions[:, None, :, None].float() * args[2])
            phase = torch.cat((phase, phase), -1)
            left, right = y.chunk(2, -1)
            return y * phase.cos().half() + torch.cat((-right, left), -1) * phase.sin().half()
        if n.op_type == "CausalScores":
            attr = {a.name: h.get_attribute_value(a) for a in n.attribute}
            scores = x.float() * args[1] * args[2].transpose(-1, -2) * attr["factor"]
            mask = torch.ones(x.shape[-2:], device=x.device, dtype=torch.bool).triu(
                1 + x.size(-1) - x.size(-2))
            scores.masked_fill_(mask, -torch.inf)
            if attention_mask is not None:
                scores.masked_fill_(~attention_mask[:, None, None, :], -torch.inf)
                scores.masked_fill_(~attention_mask[:, None, -x.size(-2):, None], 0)
            return scores
        return super().execute(n, args)


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def generate_batch(engine, tokenizer, sequences, max_tokens):
    """Return generated token IDs for one batch of already-tokenized prompts."""
    encoded = tokenizer.pad({"input_ids": sequences}, return_tensors="pt", padding=True)
    ids = encoded.input_ids.to(engine.device)
    attention_mask = encoded.attention_mask.to(engine.device).bool()
    cache = {}
    finished = torch.zeros((len(sequences), 1), device=engine.device, dtype=torch.bool)
    generated = []
    step_ids = ids
    try:
        for _ in range(max_tokens):
            next_id = engine(step_ids, attention_mask, cache).argmax(-1, keepdim=True)
            next_id.masked_fill_(finished, tokenizer.eos_token_id)
            generated.append(next_id)
            finished |= next_id.eq(tokenizer.eos_token_id)
            attention_mask = torch.cat((attention_mask, torch.ones_like(finished)), 1)
            step_ids = next_id
            if finished.all().item():
                break
        tokens = torch.cat(generated, 1).tolist()
        eos = tokenizer.eos_token_id
        return [row[:row.index(eos) + 1] if eos in row else row for row in tokens]
    finally:
        cache.clear()


def main():
    parser = argparse.ArgumentParser(description="Generate with the clean INT8 Llama 2 graph")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--input", type=Path, help="JSONL file of objects with a prompt field; otherwise read stdin")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--tokens", type=int, default=64, help="maximum new tokens")
    args = parser.parse_args()
    if args.batch_size < 1 or args.tokens < 1:
        parser.error("--batch-size and --tokens must be positive")
    lines = args.input.open(encoding="utf-8") if args.input else sys.stdin
    with lines:
        try:
            prompts = [json.loads(line)["prompt"] for line in lines if line.strip()]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            parser.error(f"input must be JSONL with a prompt field: {exc}")
    if not prompts or any(not isinstance(p, str) or not p.strip() for p in prompts):
        parser.error("input must contain nonempty prompts")
    print("Loading tokenizer and INT8 model...", file=sys.stderr, flush=True)
    tokenizer = load_tokenizer()
    engine = BatchedEngine(args.model)
    sequences = tokenizer([f"[INST] {p.strip()} [/INST]" for p in prompts]).input_ids
    completed = skipped = 0

    def process(indices):
        nonlocal completed, skipped
        try:
            output = generate_batch(engine, tokenizer, [sequences[i] for i in indices], args.tokens)
            for i, ids in zip(indices, output, strict=True):
                print(json.dumps({"index": i, "prompt": prompts[i],
                                  "text": tokenizer.decode(ids, skip_special_tokens=True).strip(),
                                  "tokens": ids}, ensure_ascii=False), flush=True)
            completed += len(indices)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if len(indices) == 1:
                skipped += 1
                print(f"Prompt {indices[0]} exceeds GPU memory; skipped", file=sys.stderr, flush=True)
            else:
                mid = len(indices) // 2
                process(indices[:mid])
                process(indices[mid:])
        print(f"Progress: {completed + skipped}/{len(prompts)} ({completed} complete, {skipped} OOM)",
              file=sys.stderr, flush=True)

    for start in range(0, len(prompts), args.batch_size):
        indices = list(range(start, min(start + args.batch_size, len(prompts))))
        indices.sort(key=lambda i: len(sequences[i]), reverse=True)
        process(indices)


if __name__ == "__main__":
    main()
