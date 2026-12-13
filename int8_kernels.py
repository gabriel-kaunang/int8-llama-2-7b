"""CUDA kernels for dynamic row quantization and batched INT8 attention."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _requant(A, AS, AW, B, BS, BW, OUT, SCALE, N: tl.constexpr,
             GATED: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    i = row * N + col
    x = tl.load(A + i, col < N, 0).to(tl.float32)
    x *= tl.load(AS + row) * tl.load(AW + col, col < N, 0)
    if GATED:
        up = tl.load(B + i, col < N, 0).to(tl.float32)
        up *= tl.load(BS + row) * tl.load(BW + col, col < N, 0)
        x = x * tl.sigmoid(x) * up
    scale = tl.maximum(tl.max(tl.abs(x), 0) / 127., 1e-12)
    tl.store(OUT + i, libdevice.rint(x / scale).to(tl.int8), col < N)
    tl.store(SCALE + row, scale)


def requant(first, second=None):
    """Rescale INT32 accumulators in registers and write INT8 rows plus scales."""
    acc, act_scale, weight_scale = first
    rows, width = acc.shape
    out = torch.empty_like(acc, dtype=torch.int8)
    scale = torch.empty_like(act_scale)
    with torch.cuda.device(acc.device):
        _requant[(rows,)](acc, act_scale, weight_scale, *(second or first),
                          out, scale, width, second is not None,
                          triton.next_power_of_2(width))
    return out, scale


@triton.jit
def _bmm(A, B, C, M: tl.constexpr, N, K,
         ah, am, ak, bh, bk, bn, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    h = tl.program_id(2)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.int32)
    packed_k = tl.arange(0, BK // 4)
    for chunk in range(tl.cdiv(K, BK)):
        pos = chunk * BK + packed_k * 4
        a0 = tl.load(A + h*ah + m[:, None]*am + (pos[None, :]+0)*ak,
                     (m[:, None] < M) & (pos[None, :] + 0 < K), 0).to(tl.int32) & 255
        a1 = tl.load(A + h*ah + m[:, None]*am + (pos[None, :]+1)*ak,
                     (m[:, None] < M) & (pos[None, :] + 1 < K), 0).to(tl.int32) & 255
        a2 = tl.load(A + h*ah + m[:, None]*am + (pos[None, :]+2)*ak,
                     (m[:, None] < M) & (pos[None, :] + 2 < K), 0).to(tl.int32) & 255
        a3 = tl.load(A + h*ah + m[:, None]*am + (pos[None, :]+3)*ak,
                     (m[:, None] < M) & (pos[None, :] + 3 < K), 0).to(tl.int32) & 255
        b0 = tl.load(B + h*bh + (pos[:, None]+0)*bk + n[None, :]*bn,
                     (pos[:, None] + 0 < K) & (n[None, :] < N), 0).to(tl.int32) & 255
        b1 = tl.load(B + h*bh + (pos[:, None]+1)*bk + n[None, :]*bn,
                     (pos[:, None] + 1 < K) & (n[None, :] < N), 0).to(tl.int32) & 255
        b2 = tl.load(B + h*bh + (pos[:, None]+2)*bk + n[None, :]*bn,
                     (pos[:, None] + 2 < K) & (n[None, :] < N), 0).to(tl.int32) & 255
        b3 = tl.load(B + h*bh + (pos[:, None]+3)*bk + n[None, :]*bn,
                     (pos[:, None] + 3 < K) & (n[None, :] < N), 0).to(tl.int32) & 255
        a = a0 | (a1 << 8) | (a2 << 16) | (a3 << 24)
        b = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        partial = tl.inline_asm_elementwise(
            "dp4a.s32.s32 $0, $1, $2, 0;", constraints="=r,r,r",
            args=[a[:, :, None], b[None, :, :]], dtype=tl.int32,
            is_pure=True, pack=1)
        acc += tl.sum(partial, axis=1)
    tl.store(C + (h*M + m[:, None])*N + n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))


def bmm(a, b):
    """Multiply INT8 [batch, heads, M, K] and [batch, heads, K, N]."""
    batch, heads, m, k = a.shape
    n = b.shape[-1]
    a = a.flatten(0, 1)
    b = b.flatten(0, 1)
    out = torch.empty((batch, heads, m, n), device=a.device, dtype=torch.int32)
    with torch.cuda.device(a.device):
        _bmm[(triton.cdiv(m, 16), triton.cdiv(n, 32), batch*heads)](
            a, b, out, m, n, k, *a.stride(), *b.stride(), 16, 32, 32)
    return out


@triton.jit
def _gemv(X, W, OUT, K4: tl.constexpr, BLOCK: tl.constexpr):
    # Each packed int32 contains four signed INT8 values. dp4a computes
    # their four products and accumulates into an exact INT32 partial sum.
    n = tl.program_id(0) * 4 + tl.arange(0, 4)
    k = tl.arange(0, BLOCK)
    x = tl.load(X + k, k < K4, 0)
    w = tl.load(W + n[:, None] * K4 + k[None, :], k[None, :] < K4, 0)
    partial = tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, 0;", constraints="=r,r,r",
        args=[w, x[None, :]], dtype=tl.int32, is_pure=True, pack=1)
    tl.store(OUT + n, tl.sum(partial, axis=1))


def decode_gemv(row, weight):
    outputs, width = weight.shape
    acc = torch.empty((1, outputs), device=row.device, dtype=torch.int32)
    _gemv[(outputs // 4,)](row.view(torch.int32), weight.view(torch.int32),
                           acc, width // 4, triton.next_power_of_2(width // 4))
    return acc


@triton.jit(do_not_specialize=["width"])
def _quant_rows(X, Y, S, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offsets = row * width + col
    x = tl.load(X + offsets, col < width, 0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=0) * (1.0 / 127.0), 1e-12)
    tl.store(S + row, scale)
    tl.store(Y + offsets, libdevice.rint(tl.div_rn(x, scale)).to(tl.int8), col < width)


def quantize_contiguous(x):
    width = x.size(-1)
    codes = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty((*x.shape[:-1], 1), dtype=torch.float32, device=x.device)
    with torch.cuda.device(x.device):
        _quant_rows[(x.numel() // width,)](x, codes, scales, width,
                                           triton.next_power_of_2(width),
                                           enable_fp_fusion=False)
    return codes, scales


def quantize_rows(x):
    if x.is_cuda and x.is_contiguous() and 0 < x.size(-1) <= 16384:
        return quantize_contiguous(x)
    x = x.float()
    scale = (x.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(1e-12)
    return (x / scale).round().clamp(-127, 127).to(torch.int8), scale
