"""bpurt: run compiled BPU graphs (.hbm) on RDK S100 / S100P / S600 through libbpu alone.

    import bpurt
    m = bpurt.Model.open("model.hbm")
    g = bpurt.Graph(m)                  # the file's first graph; or Graph(m, "name")
    outs = g(image)                     # copy inputs in, run, copy outputs out

`g.input(i)` / `g.output(i)` are numpy views straight onto the BPU's memory: write an input
view, then `g.run()` (which cleans inputs and invalidates outputs by default), then read the
output views. Streams and events queue work asynchronously (see `Stream`). `bpurt.ops` multiplies
int8 matrices on the BPU, exact int32 sums.
"""
import numpy as _np

from ._bpurt import __version__  # noqa: F401
from ._bpurt import (  # noqa: F401
    ANY_CORE,
    Buffer,
    Error,
    Event,
    Graph,
    GraphInfo,
    Model,
    Scratch,
    Stream,
    TensorInfo,
    allocated_bytes,
    bpu_memory,
    bpu_memory_of,
    bpu_status,
    device,
    priority_from_ucp,
    trace_start,
    trace_stop,
    tracing,
)

from . import ops  # noqa: E402,F401

__all__ = [
    "ANY_CORE", "Buffer", "Error", "Event", "Graph", "GraphInfo", "Model", "Scratch", "Stream", "TensorInfo",
    "allocated_bytes", "bpu_memory", "bpu_memory_of", "bpu_status", "buffer_of", "clean", "device",
    "empty", "empty_for", "invalidate", "ops", "priority_from_ucp", "trace_start", "trace_stop", "tracing",
]

# ---------------------------------------------------------------- arrays in BPU memory
#
# BPU memory is ordinary memory the CPU maps (cached): a numpy array can live in it, be written
# in place by numpy or OpenCV, and be bound to a graph without a copy. The CPU's caches are the
# only thing between the two: clean() after the CPU wrote, invalidate() after the BPU did
# (Graph.run() does both for the tensors bound to it, by default).

_NAMES = {"uint8": "u8", "int8": "s8", "bool": "bool", "int16": "s16", "uint16": "u16", "float16": "f16",
          "int32": "s32", "uint32": "u32", "float32": "f32", "int64": "s64", "uint64": "u64", "float64": "f64"}
_DTYPES = {v: _np.dtype(k) for k, v in _NAMES.items()}


def _name(dtype):
    dt = _np.dtype(dtype)
    if dt.name not in _NAMES:
        raise ValueError(f"no BPU element type for {dt}")
    return _NAMES[dt.name]


def empty(shape, dtype=_np.uint8):
    """A new C-ordered numpy array in BPU memory of its own (zero-filled)."""
    shape = tuple(int(d) for d in (shape if hasattr(shape, "__len__") else (shape,)))
    n = int(_np.prod(shape, dtype=_np.int64)) * _np.dtype(dtype).itemsize
    return Buffer.create(max(n, 1)).numpy(_name(dtype), list(shape))


def empty_for(tensor):
    """A numpy array laid out exactly as a graph's tensor (its strides, row padding included),
    in BPU memory of its own: Graph.bind_input / bind_output take it as it is."""
    if any(s < 0 for s in tensor.strides):
        raise ValueError(f"{tensor.name} takes its strides at run time: make the array with empty() and "
                         "bind it, which sets the strides from the array")
    raw = Buffer.create(tensor.buffer_size).numpy("u8")
    return _np.ndarray(tuple(tensor.dims), dtype=_DTYPES[tensor.dtype], buffer=raw, offset=tensor.offset,
                       strides=tuple(tensor.strides))


def _bounds(a):
    if any(s < 0 for s in a.strides):
        raise ValueError("arrays with negative strides are not taken")
    lo = a.__array_interface__["data"][0]
    hi = lo + (sum((d - 1) * s for d, s in zip(a.shape, a.strides)) + a.itemsize if a.size else 0)
    return lo, hi


def buffer_of(a):
    """(Buffer, offset) of the BPU memory numpy array `a` lies in: its lowest byte is at
    `offset`. ValueError for an array in ordinary memory."""
    lo, hi = _bounds(a)
    found = Buffer.containing(lo)
    if found is None:
        raise ValueError("this array is not in BPU memory: make it with bpurt.empty() / empty_for(), "
                         "or use a graph's own input / output views")
    b, off = found
    if hi - lo > b.size - off:
        raise ValueError("this array runs past the end of its BPU buffer")
    return b, off


def clean(a):
    """Write the CPU's caches over array `a` back to memory (after the CPU wrote it)."""
    b, off = buffer_of(a)
    lo, hi = _bounds(a)
    b.clean(off, hi - lo)


def invalidate(a):
    """Drop the CPU's cache lines over array `a` (after the BPU wrote it)."""
    b, off = buffer_of(a)
    lo, hi = _bounds(a)
    b.invalidate(off, hi - lo)


def _strip(dims):
    dims = list(dims)
    while len(dims) > 1 and dims[0] == 1:
        dims.pop(0)
    return dims


def _bind(graph, i, a, output):
    t = (graph.outputs if output else graph.inputs)[i]
    if a.dtype != _DTYPES.get(t.dtype):
        raise ValueError(f"{t.name} holds {t.dtype}, the array {a.dtype}")
    if _strip(a.shape) != _strip(t.dims):
        raise ValueError(f"{t.name} has shape {list(t.dims)}, the array {list(a.shape)}")
    lead = a.ndim - len(_strip(a.shape))
    tlead = len(t.dims) - len(_strip(t.dims))
    body = list(a.strides[lead:])
    plane = a.strides[lead] * a.shape[lead] if a.ndim > lead else a.itemsize
    strides = [plane] * tlead + body   # dimensions of one before it: the whole plane apart
    if any(s < 0 for s in t.strides):
        if output:
            raise ValueError(f"{t.name}: an output with strides given at run time")
        graph.set_input_strides(i, strides)
    else:
        for d, (n, want, got) in enumerate(zip(t.dims, t.strides, strides)):
            if n > 1 and want != got:
                raise ValueError(f"{t.name} has strides {list(t.strides)}, the array {strides}: make it with "
                                 "bpurt.empty_for(graph.inputs[i]) (or outputs[i])")
    b, off = buffer_of(a)
    if off < t.offset:
        raise ValueError(f"{t.name} starts {t.offset} bytes into its buffer; the array {off} bytes into its own")
    return b, off - t.offset


_bind_input, _bind_output = Graph.bind_input, Graph.bind_output


def _bind_input_any(self, i, buffer, offset=0):
    """Bind a Buffer (from `offset`), or a numpy array in BPU memory laid out as input `i`
    (strides given at run time are taken from the array)."""
    if isinstance(buffer, _np.ndarray):
        buffer, offset = _bind(self, i, buffer, False)
    _bind_input(self, i, buffer, offset)


def _bind_output_any(self, i, buffer, offset=0):
    """Bind a Buffer (from `offset`), or a numpy array in BPU memory laid out as output `i`."""
    if isinstance(buffer, _np.ndarray):
        buffer, offset = _bind(self, i, buffer, True)
    _bind_output(self, i, buffer, offset)


Graph.bind_input = _bind_input_any
Graph.bind_output = _bind_output_any


def _call(self, *inputs, copy=True):
    """Run on `inputs` (array-likes in input order, each of the input's shape) and return the
    outputs: copies by default, else views that the next run overwrites."""
    if len(inputs) != len(self.inputs):
        raise ValueError(f"{self.info.name} takes {len(self.inputs)} inputs, got {len(inputs)}")
    for i, a in enumerate(inputs):
        dst = self.input(i)
        src = _np.asarray(a)
        if src.shape != dst.shape:
            src = src.reshape(dst.shape)
        _np.copyto(dst, src, casting="same_kind")
    self.run()
    outs = [self.output(i) for i in range(len(self.outputs))]
    return [o.copy() for o in outs] if copy else outs


Graph.__call__ = _call
