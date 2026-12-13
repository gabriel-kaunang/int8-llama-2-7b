"""Export Llama 2 7B weights as an INT8 ONNX graph for run.py."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
from safetensors import safe_open
from huggingface_hub import snapshot_download

DOMAIN = "research.llama"
HIDDEN, INTERMEDIATE, HEADS, HEAD_SIZE, VOCAB, LAYERS = 4096, 11008, 32, 128, 32000, 32


class Export:
    def __init__(self):
        self.nodes = []
        self.inits = []
        self.values = []

    def node(self, op, inputs, outputs, name, *, domain=DOMAIN, **attrs):
        self.nodes.append(h.make_node(op, inputs, outputs, name=name, domain=domain, **attrs))

    def info(self, name, dtype, dims):
        self.values.append(h.make_tensor_value_info(name, dtype, dims))

    def initializer(self, name, dtype, shape, data):
        raw = np.ascontiguousarray(data).tobytes()
        self.inits.append((name, dtype, shape, raw))

    def build_graph(self):
        B, S, H, I, N, D = "batch", "sequence", HIDDEN, INTERMEDIATE, HEADS, HEAD_SIZE
        F16, F32, I8, I32 = T.FLOAT16, T.FLOAT, T.INT8, T.INT32
        self.info("ids", T.INT64, [B, S])
        self.info("logits", F16, [B, VOCAB])
        self.node("Embedding", ["ids", "embedding.weight"], ["embedding"], "embedding")
        self.info("embedding", F16, [B, S, H])

        for layer in range(LAYERS):
            p = f"block.{layer}."
            prev = "embedding" if layer == 0 else f"block.{layer-1}.residual"
            self.node("RMSNorm", [prev, p+"input_norm.weight"], [p+"input_norm"],
                      p+"input_norm", epsilon=1e-5)
            self.info(p+"input_norm", F16, [B,S,H])
            self.node("QuantizeRows", [p+"input_norm"], [p+"attention_input.0",p+"attention_input.1"], p+"attention_input")
            self.info(p+"attention_input.0", I8, [B,S,H]); self.info(p+"attention_input.1", F32, [B,S,1])
            for proj, width in (("q",HIDDEN),("k",HIDDEN),("v",HIDDEN)):
                self._projection(p, proj, width, B,S,H,I32,F16,I8,F32)
                self.node("QuantizeRows", [p+proj+".rescale"], [p+proj+".quant.0",p+proj+".quant.1"], p+proj+".quant")
                self.info(p+proj+".quant.0",I8,[B,S,width]); self.info(p+proj+".quant.1",F32,[B,S,1])
                self.node("SplitHeads", [p+proj+".quant.0"], [p+proj+".heads"], p+proj+".heads", heads=HEADS)
                self.info(p+proj+".heads",I8,[B,N,S,D])
                self.node("HeadScale", [p+proj+".quant.1"], [p+proj+".scale_heads"], p+proj+".scale_heads")
                self.info(p+proj+".scale_heads",F32,[B,1,S,1])
                if proj in ("q","k"):
                    self.node("RoPE", [p+proj+".heads",p+proj+".scale_heads","inverse_frequency"], [p+proj+".rope"], p+proj+".rope")
                    self.info(p+proj+".rope",F16,[B,N,S,D])
                    self.node("QuantizeRows", [p+proj+".rope"], [p+proj+".post_rope.0",p+proj+".post_rope.1"], p+proj+".post_rope")
                    self.info(p+proj+".post_rope.0",I8,[B,N,S,D]); self.info(p+proj+".post_rope.1",F32,[B,N,S,1])
            self.node("TransposeLast", [p+"k.post_rope.0"], [p+"key_transpose"], p+"key_transpose")
            self.info(p+"key_transpose",I8,[B,N,D,S])
            self.node("MatMulInteger", [p+"q.post_rope.0",p+"key_transpose"], [p+"qk"], p+"qk", domain="")
            self.info(p+"qk",I32,[B,N,S,S])
            self.node("CausalScores", [p+"qk",p+"q.post_rope.1",p+"k.post_rope.1"], [p+"scores"], p+"scores", factor=1/math.sqrt(HEAD_SIZE))
            self.info(p+"scores",F32,[B,N,S,S])
            self.node("Softmax", [p+"scores"], [p+"probs"], p+"probs", axis=-1, domain="")
            self.info(p+"probs",F32,[B,N,S,S])
            self.node("TransposeLast", [p+"v.scale_heads"], [p+"value_scale_transpose"], p+"value_scale_transpose")
            self.info(p+"value_scale_transpose",F32,[B,1,1,S])
            self.node("Mul", [p+"probs",p+"value_scale_transpose"], [p+"weighted_probs"], p+"weighted_probs", domain="")
            self.info(p+"weighted_probs",F32,[B,N,S,S])
            self.node("QuantizeRows", [p+"weighted_probs"], [p+"prob_quant.0",p+"prob_quant.1"], p+"prob_quant")
            self.info(p+"prob_quant.0",I8,[B,N,S,S]); self.info(p+"prob_quant.1",F32,[B,N,S,1])
            self.node("MatMulInteger", [p+"prob_quant.0",p+"v.heads"], [p+"pv"], p+"pv", domain="")
            self.info(p+"pv",I32,[B,N,S,D])
            self.node("MergeContext", [p+"pv",p+"prob_quant.1"], [p+"context"], p+"context")
            self.info(p+"context",F16,[B,S,H])
            self.node("QuantizeRows", [p+"context"], [p+"o_input.0",p+"o_input.1"], p+"o_input")
            self.info(p+"o_input.0",I8,[B,S,H]); self.info(p+"o_input.1",F32,[B,S,1])
            self._projection(p,"o",HIDDEN,B,S,H,I32,F16,I8,F32)
            self.node("Add", [prev,p+"o.rescale"], [p+"attention_residual"], p+"attention_residual", domain="")
            self.info(p+"attention_residual",F16,[B,S,H])
            self.node("RMSNorm", [p+"attention_residual",p+"post_norm.weight"], [p+"post_norm"], p+"post_norm", epsilon=1e-5)
            self.info(p+"post_norm",F16,[B,S,H])
            self.node("QuantizeRows", [p+"post_norm"], [p+"mlp_input.0",p+"mlp_input.1"], p+"mlp_input")
            self.info(p+"mlp_input.0",I8,[B,S,H]); self.info(p+"mlp_input.1",F32,[B,S,1])
            for proj in ("gate","up"):
                self._projection(p,proj,I,B,S,H,I32,F16,I8,F32)
            self.node("SiLUMul", [p+"gate.rescale",p+"up.rescale"], [p+"mlp_hidden"], p+"mlp_hidden")
            self.info(p+"mlp_hidden",F16,[B,S,I])
            self.node("QuantizeRows", [p+"mlp_hidden"], [p+"down_input.0",p+"down_input.1"], p+"down_input")
            self.info(p+"down_input.0",I8,[B,S,I]); self.info(p+"down_input.1",F32,[B,S,1])
            self._projection(p,"down",HIDDEN,B,S,I,I32,F16,I8,F32)
            self.node("Add", [p+"attention_residual",p+"down.rescale"], [p+"residual"], p+"residual", domain="")
            self.info(p+"residual",F16,[B,S,H])

        final = "block.31.residual"
        self.node("RMSNorm", [final,"final_norm.weight"], ["final_norm"], "final_norm", epsilon=1e-5)
        self.info("final_norm",F16,[B,S,H])
        self.node("LastToken", ["final_norm"], ["last_token"], "last_token")
        self.info("last_token",F16,[B,H])
        self.node("MatMul", ["last_token","lm_head.weight"], ["logits"], "lm_head", domain="")
        return h.make_graph(self.nodes, "llama2_int8", [self.values[0]], [self.values[1]],
                            self.inits, value_info=self.values[2:])

    def _projection(self,p,name,out_width,B,S,in_width,I32,F16,I8,F32):
        self.node("MatMulInteger", [p+"attention_input.0" if name in ("q","k","v") else
                                    p+"o_input.0" if name=="o" else
                                    p+"mlp_input.0" if name in ("gate","up") else p+"down_input.0",
                                    p+name+".weight"], [p+name], p+name, domain="")
        self.info(p+name,I32,[B,S,out_width])
        act = (p+"attention_input.1" if name in ("q","k","v") else
               p+"o_input.1" if name=="o" else
               p+"mlp_input.1" if name in ("gate","up") else p+"down_input.1")
        self.node("Rescale", [p+name,act,p+name+".scale"], [p+name+".rescale"], p+name+".rescale")
        self.info(p+name+".rescale",F16,[B,S,out_width])


def source_name(target):
    if target == "embedding.weight": return "model.embed_tokens.weight", "embedding"
    if target == "final_norm.weight": return "model.norm.weight", "half"
    if target == "lm_head.weight": return "lm_head.weight", "lm"
    layer, tail = target.split(".",2)[1:]
    if tail in ("input_norm.weight","post_norm.weight"):
        name = "input_layernorm" if tail.startswith("input") else "post_attention_layernorm"
        return f"model.layers.{layer}.{name}.weight", "half"
    if tail.endswith(".weight"):
        projection = tail.split(".")[0]
        hf_projection = {"q":"q_proj","k":"k_proj","v":"v_proj","o":"o_proj",
                         "gate":"gate_proj","up":"up_proj","down":"down_proj"}[projection]
        return f"model.layers.{layer}.{'self_attn' if projection in ('q','k','v','o') else 'mlp'}.{hf_projection}.weight", "int8"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf", help="Hugging Face model ID or local checkpoint")
    parser.add_argument("--output", type=Path, default=Path("outputs/int8-onnx"), help="directory for model.onnx and weights.bin")
    args = parser.parse_args()
    source = Path(args.model)
    model_dir = source if source.is_dir() else Path(snapshot_download(
        repo_id=args.model, allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"]))
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        parser.error(f"expected sharded safetensors checkpoint at {model_dir}")
    index = json.loads(index_path.read_text())
    e = Export()
    args.output.mkdir(parents=True,exist_ok=True)
    weight_path=args.output/"weights.bin"
    readers={}
    try:
        with weight_path.open("wb") as stream:
            for target, dtype, shape in _initializer_specs():
                if target.endswith(".scale"):
                    # Its per-output scale is emitted while exporting the weight tensor.
                    continue
                if target == "inverse_frequency":
                    data=np.power(10000.0,-np.arange(0,HEAD_SIZE,2,dtype=np.float32)/HEAD_SIZE)
                    tensor_type=T.FLOAT
                else:
                    key, mode=source_name(target)
                    if key is None:
                        raise KeyError(target)
                    if target=="lm_head.weight" and key not in index["weight_map"]:
                        key="model.embed_tokens.weight"
                    shard=index["weight_map"][key]
                    if shard not in readers:
                        readers[shard]=safe_open(model_dir/shard,framework="numpy")
                    data=readers[shard].get_tensor(key)
                    if mode=="int8":
                        # Source is [out, in]. Use one symmetric scale per output channel.
                        scale=np.maximum(np.max(np.abs(data.astype(np.float32)),axis=1)/127.0,1e-12)
                        quant=np.rint(data.astype(np.float32)/scale[:,None]).clip(-127,127).astype(np.int8)
                        data=quant.T.copy()
                        scale_name=target.removesuffix(".weight")+".scale"
                        _write_external(e.inits,stream,scale_name,T.FLOAT,scale.shape,scale.tobytes())
                    elif mode=="lm":
                        data=data.T.copy()
                    else:
                        data=data.astype(np.float16,copy=False)
                    tensor_type=T.INT8 if mode=="int8" else T.FLOAT16
                if tuple(data.shape)!=tuple(shape):
                    raise ValueError(f"{target}: expected {shape}, got {data.shape}")
                _write_external(e.inits,stream,target,tensor_type,shape,np.ascontiguousarray(data).tobytes())
                print(f"Exported {target}",flush=True)
    finally:
        readers.clear()
    graph = e.build_graph()
    model=onnx.helper.make_model(graph,producer_name="int8-llama2-exporter",
            opset_imports=[h.make_opsetid("",18),h.make_opsetid(DOMAIN,1)])
    model.ir_version=9
    onnx.save_model(model,args.output/"model.onnx")
    onnx.checker.check_model(str(args.output/"model.onnx"),full_check=False)
    print(f"Export complete: {args.output/'model.onnx'} and {weight_path}",flush=True)


def _write_external(initializers,stream,name,dtype,shape,raw):
    offset=stream.tell()
    stream.write(raw)
    tensor=onnx.TensorProto(name=name,data_type=dtype,dims=shape,data_location=onnx.TensorProto.EXTERNAL)
    for key,value in (("location","weights.bin"),("offset",str(offset)),("length",str(len(raw)))):
        entry=tensor.external_data.add(); entry.key=key; entry.value=value
    initializers.append(tensor)


def _initializer_specs():
    yield "embedding.weight",T.FLOAT16,(VOCAB,HIDDEN)
    yield "inverse_frequency",T.FLOAT,(HEAD_SIZE//2,)
    for layer in range(LAYERS):
        p=f"block.{layer}."
        yield p+"input_norm.weight",T.FLOAT16,(HIDDEN,)
        for name,width in (("q",HIDDEN),("k",HIDDEN),("v",HIDDEN),("o",HIDDEN),
                           ("gate",INTERMEDIATE),("up",INTERMEDIATE),("down",HIDDEN)):
            yield p+name+".weight",T.INT8,(HIDDEN if name!="down" else INTERMEDIATE,width)
            yield p+name+".scale",T.FLOAT,(width,)
        yield p+"post_norm.weight",T.FLOAT16,(HIDDEN,)
    yield "final_norm.weight",T.FLOAT16,(HIDDEN,)
    yield "lm_head.weight",T.FLOAT16,(HIDDEN,VOCAB)


if __name__=="__main__":
    main()
