"""bpurt: run compiled BPU graphs (.hbm) on RDK S100 / S100P / S600 through libbpu alone.

    import bpurt
    m = bpurt.Model.open("model.hbm")
    g = bpurt.Graph(m)                  # the file's first graph; or Graph(m, "name")
    outs = g(image)                     # copy inputs in, run, copy outputs out

`g.input(i)` / `g.output(i)` are numpy views straight onto the BPU's memory: write an input
view, then `g.run()` (which cleans inputs and invalidates outputs by default), then read the
output views. Streams and events queue work asynchronously (see `Stream`).
"""
import numpy as _np

from ._bpurt import __version__  # noqa: F401
from ._bpurt import (  # noqa: F401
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

__all__ = [
    "Buffer", "Error", "Event", "Graph", "GraphInfo", "Model", "Scratch", "Stream", "TensorInfo",
    "allocated_bytes", "bpu_memory", "bpu_memory_of", "bpu_status", "device", "priority_from_ucp",
    "trace_start", "trace_stop", "tracing",
]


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
