"""bpurt.ops: int8 matrix multiply on the BPU's tensor engine, exact int32 sums (a small BLAS).

    import numpy as np, bpurt.ops
    a = np.random.randint(-128, 128, (2048, 2048), np.int8)
    b = np.random.randint(-128, 128, (2048, 2048), np.int8)
    c = bpurt.ops.gemm_s8(a, b)              # int32, == a.astype(np.int64) @ b, exactly

Any M x K x N: the library cuts the problem into tiles from a pack of graphs compiled offline
(the board has no compiler), runs them back to back, and adds the sums over long K on the CPU.
Products too small for the BPU to win run on the CPU (int8 dot product, all cores). See
kernels() for the pack, last() for what a call did, estimate() for the choice before making it.
"""
import numpy as _np

from . import _bpurt

__all__ = ["estimate", "gemm_s8", "kernels", "last", "release_buffers"]


def gemm_s8(a, b, out=None, device="auto", threads=0):
    """C = a @ b for int8 a (M x K) and b (K x N): an int32 M x N array, every element exact
    (up to K = 131071; beyond, it wraps modulo 2^32). `device`: "auto" (the faster one, by the
    estimate), "bpu" (bpurt.Error without the kernel pack) or "cpu". `out`: an int32 M x N array to
    write into (rows contiguous). `threads`: CPU threads, 0 for the default (BPURT_CPU_THREADS, or
    every core, at most 16). Arrays in ordinary memory or in BPU memory alike; rows must be contiguous (other
    layouts are copied first). Releases the GIL."""
    a = _np.asarray(a)
    b = _np.asarray(b)
    if a.dtype != _np.int8 or b.dtype != _np.int8:
        raise TypeError(f"gemm_s8 takes int8 arrays, got {a.dtype} and {b.dtype}")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("gemm_s8 takes 2-D arrays")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"a is {a.shape}, b {b.shape}: a's columns must equal b's rows")
    if a.strides[1] != 1 or a.strides[0] < 0:
        a = _np.ascontiguousarray(a)
    if b.strides[1] != 1 or b.strides[0] < 0:
        b = _np.ascontiguousarray(b)
    shape = (a.shape[0], b.shape[1])
    if out is None:
        out = _np.empty(shape, _np.int32)
    elif out.dtype != _np.int32 or out.shape != shape or out.strides[1] != 4:
        raise ValueError(f"out must be an int32 array of shape {shape} with contiguous rows")
    _bpurt._gemm_s8s32(a, b, out, device, int(threads))
    return out


def kernels():
    """The BPU kernel pack: found, path, march, bytes, tiles (graph, m, k, n, ms), and why_not
    when it is missing. Looked for in $BPURT_OPS_DIR, then <libdir>/../share/bpurt/ops."""
    return _bpurt._gemm_kernels()


def last():
    """What the last gemm_s8 of this thread did: device, tile, launches, estimate_ms, total_ms,
    bpu_ms, stage_ms (copying a and b in), store_ms (copying tiles out), wait_ms."""
    return _bpurt._gemm_last()


def estimate(m, k, n, threads=0):
    """The estimate gemm_s8 decides on, in ms, without running: bpu_ms (inf without the pack),
    cpu_ms, and the tile and launches the BPU would use."""
    return _bpurt._gemm_estimate(int(m), int(k), int(n), int(threads))


def release_buffers():
    """Free the BPU memory gemm_s8 keeps between calls (the next call allocates again)."""
    _bpurt._gemm_release_buffers()
