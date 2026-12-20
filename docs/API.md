# bpurt Python API reference

**English** | [简体中文](API.zh.md)

Complete reference for the `bpurt` Python package: the nanobind module `bpurt._bpurt` over the C++
library, plus the helpers in [`python/bpurt/__init__.py`](../python/bpurt/__init__.py). For the C++
API see [`CPP_API.md`](CPP_API.md) (the headers under [`include/bpurt/`](../include/bpurt/) are the
source of truth); the names map 1:1, Python snake_case ⇄ C++ camelCase.

- [Install](#install) · [Conventions](#conventions) · [A first program](#a-first-program)
- [Module attributes](#module-attributes)
- Models and graphs: [Model](#model) · [GraphInfo](#graphinfo) · [TensorInfo](#tensorinfo) ·
  [Graph](#graph)
- Memory: [Buffer](#buffer) · [Scratch](#scratch) · [Arrays in BPU memory](#arrays-in-bpu-memory)
- [Image inputs](#image-inputs-strides-given-at-run-time)
- [Streams and events](#streams-and-events) · [Several cores](#several-cores-s600)
- [Device, memory and load](#device-memory-and-load) · [Timeline](#timeline) ·
  [Priority](#priority) · [Matrix multiply (bpurt.ops)](#matrix-multiply-bpurtops)
- [Environment variables](#environment-variables) ·
  [What the Python package leaves out](#what-the-python-package-leaves-out)

## Install

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge bpurt
python -c "import bpurt; print(bpurt.__version__, bpurt.device())"
```

From a source build, use the package in the build tree with `PYTHONPATH=build/python`; installed, it
is in `<prefix>/lib/pythonX.Y/site-packages/bpurt`. See the [README](../README.en.md#quickstart).

Everything that touches the BPU runs only on an RDK S100 / S100P / S600 board. `import bpurt` needs
the board's `libbpu.so` (`/usr/hobot/lib`).

## Conventions

- **Views, not copies.** `Graph.input(i)`, `Graph.output(i)` and `Buffer.numpy()` are numpy arrays
  over BPU memory, laid out with the tensor's own strides (row padding included). Each view keeps
  the Buffer it looks at alive. A tensor whose strides are not whole elements, or whose elements
  are packed 4-bit (`s4x2`), is shown as a flat `uint8` array of its bytes.
- **CPU caches.** BPU memory is cached by the CPU. Write CPU caches back (*clean*) after the CPU
  wrote and before the BPU reads; drop them (*invalidate*) after the BPU wrote and before the CPU
  reads. `Graph.run()` and `Graph.submit()` do both for the tensors bound to the graph by default
  (`clean_inputs=True`, `invalidate_outputs=True`) — unlike the C++ `RunOptions`, whose
  `clean_inputs` defaults to `false`. `Stream.launch()` follows C++: `clean_inputs=False`.
- **Element types** carry bpurt's names; `TensorInfo.dtype` is one of these strings:

  | bpurt | numpy | bpurt | numpy |
  |---|---|---|---|
  | `u8` | `uint8` | `s32` | `int32` |
  | `s8` | `int8` | `u32` | `uint32` |
  | `bool` | `bool` | `f32` | `float32` |
  | `s16` | `int16` | `s64` | `int64` |
  | `u16` | `uint16` | `u64` | `uint64` |
  | `f16` | `float16` | `f64` | `float64` |
  | `s4x2` | — (two 4-bit values per byte) | | |

- **Errors.** What the runtime refuses or fails at raises `bpurt.Error` (an `Exception`), with a
  message that says why. The helpers in `__init__.py` raise `ValueError` for an array they cannot
  take.
- **Threads.** Calls that wait for the BPU release the GIL: `Model.open`, `Graph.prepare`,
  `Graph.run`, `Graph.submit`, `Graph.wait`, `Graph.reset`, `Event.synchronize`,
  `Stream.synchronize`, `Stream.close`. A `Graph` is not thread-safe: use one from one thread at a
  time (other graphs may run on other threads meanwhile).
- **Lifetimes.** A `Graph` keeps its `Model` alive, a binding keeps its `Buffer` alive, a view keeps
  its `Buffer` alive.

## A first program

```python
import bpurt, numpy as np

for g in bpurt.Model.describe("model.hbm"):          # nothing is loaded yet
    print(g.name, g.inputs, g.cpu_ops, g.unsupported or "runs here")

m = bpurt.Model.open("model.hbm")
g = bpurt.Graph(m)                                    # the first graph; Graph(m, "name") for another
x = np.random.rand(*g.inputs[0].dims).astype(np.float32)
y = g(x)[0]                                           # copy in, run, copy out
print(g.last_run)                                     # {'total_ms': ..., 'bpu_ms': ..., ...}

np.copyto(g.input(0), x)                              # or: write the input view in place,
g.run()                                               # run (clean inputs, invalidate outputs),
print(g.output(0).max())                              # and read the output view in place
```

## Module attributes

| Name | What it is |
|---|---|
| `bpurt.__version__` | the loaded library's version, `"major.minor.patch"` (`bpurt::version()`) |
| `bpurt.ANY_CORE` | for `Graph(core=bpurt.ANY_CORE)`: each run goes to the least busy core (`bpurt::kAnyCore`) |
| `bpurt.Error` | the exception the runtime raises (`bpurt::Error`) |

## Model

One `.hbm` file: parsed, copied into BPU memory once and relocated. Its graphs share the weights
and, by default, one `Scratch`.

```python
m = bpurt.Model.open(path, one_block_max=1 << 30)
```

- **`Model.open(path, one_block_max=1 << 30)`** — load a file. A file is loaded once per process:
  opening a path already open (compared by real path) gives the same `Model`, and `one_block_max`
  is then ignored. A file that needs at most `one_block_max` bytes of BPU memory is loaded as one
  block, a larger one as two (its constants and the rest); `0` always loads one block. The
  constants are one block in any case, so a model loads only if a block that large is free.
  Raises `bpurt.Error` when the file cannot be read or loaded. A file whose graphs cannot all run
  here still loads; it is `Graph(...)` that refuses them.
- **`Model.describe(path) -> list[GraphInfo]`** — every graph of a file, without loading it into
  BPU memory, including whether it runs on this board (`GraphInfo.unsupported`).
- **`Model.file_description(path) -> str`** — the file's own description, the one the vendor
  runtime's `hbDNNGetHBMDesc` returns: the configuration the vendor's LLM toolchain embeds in a
  language model (JSON, up to megabytes), `""` for a file without one (every `hb_compile` model).
  Read without loading the file.

| Member | Type | Meaning |
|---|---|---|
| `description` | `str` | the same description, for this model |
| `path` | `str` | the file's real path |
| `march` | `str` | the BPU architecture it was compiled for: `"nash-m"`, `"nash-e"`, `"nash-p"` |
| `toolkit` | `str` | the compiler version that produced it |
| `graph_names` | `list[str]` | its graphs, in file order |
| `info(graph) -> GraphInfo` | method | one graph's description; `bpurt.Error` for a name the file does not have |
| `scratch` | `Scratch` | the scratch its graphs share by default |
| `image_bytes` | `int` | BPU memory holding the file |
| `image_blocks` | `list[int]` | the blocks of it, in bytes |

## GraphInfo

What a graph is and whether it runs here (`Model.describe`, `Model.info`, `Graph.info`). Read-only.

| Field | Type | Meaning |
|---|---|---|
| `name` | `str` | the graph's name |
| `inputs`, `outputs` | `list[TensorInfo]` | its tensors, in order |
| `bpu_nodes`, `cpu_nodes` | `int` | nodes run on the BPU, on the CPU |
| `bpu_tasks` | `int` | libbpu tasks (a node compiled for several cores has one per core) |
| `cores` | `int` | BPU cores the graph was compiled for |
| `temporary_bytes` | `int` | node-private scratch (shared between nodes) |
| `intermediate_bytes` | `int` | tensors passed between BPU and CPU nodes |
| `cpu_ops` | `list[str]` | the distinct CPU operators, e.g. `"native::MatMul"` |
| `unsupported` | `list[str]` | why bpurt cannot run it here; empty when it can |
| `description` | `str` | JSON the toolchain embedded for this graph, often empty |

## TensorInfo

One input or output. Read-only.

| Field | Type | Meaning |
|---|---|---|
| `name` | `str` | the tensor's name |
| `dtype` | `str` | element type, by bpurt name (`"f32"`, `"s16"`, … see [Conventions](#conventions)) |
| `dims` | `list[int]` | shape |
| `strides` | `list[int]` | bytes from one index to the next, per dimension; `-1` where the caller gives the stride at run time ([image inputs](#image-inputs-strides-given-at-run-time)) |
| `byte_size` | `int` | the tensor's size as its type gives it: first element to the end of the last, rounded up (to 256 bytes in the files seen), never past its memory space |
| `buffer_size` | `int` | bytes a buffer bound to this tensor must hold (for strides given at run time: at the tightest allowed) |
| `offset` | `int` | where the tensor starts inside that buffer |
| `alignment` | `int` | the boundary the bound memory must start on; strides given at run time are multiples of it too |
| `scales`, `zero_points`, `quant_axis` | `list[float]`, `list[int]`, `int` | quantisation of the stored values: `real = scale * (stored - zero_point)`. Empty for every `hb_compile` model; the vendor's LLM toolchain gives one scale per tensor (zero point 0) on its s16 inputs, caches and logits. Several scales are one per index along `quant_axis` (`-1` with one scale) |

A tensor whose quantisation bpurt cannot decode is refused rather than described wrongly.

## Graph

One graph of a model, ready to run. Its task descriptors are built in the constructor; the libbpu
tasks are configured by `prepare()` or the first run.

```python
g = bpurt.Graph(model, name=None, scratch=None, cpu_threads=0, priority=0,
                timeout_ms=60000, core=0, matmul="stock")
```

| Parameter | Meaning |
|---|---|
| `model` | the `Model` |
| `name` | the graph; `None`: the file's first graph |
| `scratch` | the `Scratch` for intermediate and temporary data; `None`: the model's own. Graphs on one Scratch take turns |
| `cpu_threads` | threads for CPU nodes, the caller included (at most 16). `0`: `BPURT_CPU_THREADS` if set, else by core count (1 below 3 cores, 2 below 12, else 4) |
| `priority` | libbpu task priority (see [Priority](#priority)) |
| `timeout_ms` | per BPU segment; a segment that takes longer fails the run |
| `core` | the BPU core a graph compiled for one core runs on, on a board with several (0..3 on the S600); `bpurt.ANY_CORE`: each run picks the least busy core. `0` elsewhere. Graphs compiled for several cores always take cores 0..n-1 |
| `matmul` | f32 `native::MatMul` CPU nodes: `"stock"` computes them bit for bit as the vendor runtime does; `"fused"` with fused multiply-adds — faster, no less accurate, not bit-identical; what BLLM's CPU plugin for the vendor runtime computes |

Raises `bpurt.Error` when the graph cannot run here (the message lists `info.unsupported`), or for a
core the board does not have; `ValueError` for another `matmul`.

### Tensors and views

| Member | Meaning |
|---|---|
| `info` | the `GraphInfo` |
| `inputs`, `outputs` | `info.inputs`, `info.outputs` |
| `input_index(name)`, `output_index(name)` | the index of a tensor, `-1` when absent |
| `input(i)`, `output(i)` | numpy view of tensor `i` in the buffer bound to it, with its strides (an input's as last set by `set_input_strides`) |
| `input_buffer(i)`, `output_buffer(i)` | the `Buffer` bound to tensor `i` |

Until a buffer is bound to a tensor, the graph allocates one of its own at the first of these calls
or the first run. An index out of range raises `bpurt.Error`.

### Binding memory

```python
g.bind_input(i, buffer, offset=0)     # a Buffer, from `offset` on
g.bind_input(i, array)                # or a numpy array in BPU memory
g.bind_output(i, buffer, offset=0)
g.bind_output(i, array)
```

A `Buffer` must hold at least the tensor's `buffer_size` bytes from `offset`, and the memory must
start on the tensor's `alignment`; `bpurt.Error` otherwise. The binding takes effect at the next run,
which rewrites only the affected task descriptors. Outputs must not overlap any other binding of the
graph (checked at that run); inputs may share memory. The same `Buffer` can be bound to an output of
one graph and an input of another — that is how an LLM's decode and prefill pass their caches.

A numpy **array** must lie in BPU memory (`bpurt.empty`, `bpurt.empty_for`, a view of either, or a
graph's own views) and match the tensor: its dtype, its shape (leading dimensions of 1 aside) and
its strides wherever the tensor fixes them. For an image input whose strides are given at run time,
the strides are taken from the array. Raises `ValueError` otherwise.

### Running

- **`run(clean_inputs=True, invalidate_outputs=True, invalidate=None, timeout_ms=0)`** — run once and
  return when done. `clean_inputs` writes the CPU caches of every input back first (its whole bound
  range); leave it off when the producer already did, or when the BPU wrote the input.
  `invalidate_outputs` drops the CPU cache lines of the outputs afterwards; `invalidate` limits that
  to a list of output indices (outputs the CPU never reads — caches passed from one graph to the
  next — need none). `timeout_ms` bounds each BPU segment of this run; `0` keeps the graph's.
- **`submit(clean_inputs=True, invalidate_outputs=True, invalidate=None)`** and **`wait()`** — start a
  run and finish it. `submit()` queues the graph's first BPU segment and returns; `wait()` does the
  rest — any CPU nodes and further BPU segments — then invalidates the outputs. A graph that is one
  BPU segment (most vision models) runs entirely while the caller does other work. Until `wait()`
  returns, the graph's buffers belong to the BPU and graphs on the same Scratch wait their turn.
  `wait()` may be called from another thread than `submit()`, but not at the same time as any other
  call on this graph. `run()` is `submit()` then `wait()`.
- **`pending`** — submitted and not yet waited for.
- **`prepare()`** — configure the libbpu tasks now rather than in the first run.
- **`g(*inputs, copy=True)`** — copy the arrays in (input order, each reshaped to the input's shape
  if needed; `same_kind` casting), `run()`, and return the outputs as a list: copies, or with
  `copy=False` the output views, which the next run overwrites. `ValueError` for the wrong number of
  inputs.
- **`last_run`** — the last run's figures, a dict:

  | Key | Meaning |
  |---|---|
  | `total_ms`, `bpu_ms`, `cpu_ms` | wall time of the run, of its BPU segments, of its CPU nodes |
  | `bpu_segments`, `cpu_regions` | how many of each it went through |
  | `core` | the core its one-core BPU nodes ran on |

Errors: a run that fails on the BPU raises `bpurt.Error`; so does `submit()` twice without
`wait()`, `wait()` without `submit()`, and data that asks a CPU kernel for something the vendor's
kernel would do out of bounds (an index out of range).

### After a failed run

A run that failed on the BPU — a timeout, a task the BPU did not finish — cancels its tasks and
leaves the graph **`broken`** (`True`): it refuses to run again. **`reset()`** frees the cancelled
tasks; the next run builds new ones from the same descriptors. Buffers and bindings stay; outputs
hold whatever the failed run left. Not while a run is in flight.

```python
try:
    g.run(timeout_ms=50)
except bpurt.Error:
    if g.broken:
        g.reset()          # no need to build the graph again
```

## Buffer

BPU memory, mapped for the device; zero-filled and cache-clean when created.

| Member | Meaning |
|---|---|
| `Buffer.create(size)` | allocate `size` bytes through libbpu |
| `size` | bytes |
| `address` | the CPU address of its first byte |
| `device_address` | the BPU's view of it, for diagnostics |
| `Buffer.containing(address)` | `(buffer, offset)` of the live Buffer of this process holding that CPU address, or `None` |
| `clean(offset=0, length=all)` | write CPU caches back (after the CPU wrote, before the BPU reads) |
| `invalidate(offset=0, length=all)` | drop CPU cache lines (after the BPU wrote, before the CPU reads) |
| `numpy(dtype="u8", shape=None, offset=0)` | a C-ordered numpy view from byte `offset`: `dtype` by bpurt name, `shape` a list (default: as many elements as fit). Keeps the buffer alive. `bpurt.Error` for an unknown dtype or a view that does not fit |

```python
b = bpurt.Buffer.create(4096)
v = b.numpy("f32", [1024])
del b                      # v keeps the memory alive
v[:] = 1.5
```

## Scratch

Memory for the intermediate and temporary data of graphs that never run at the same time. A
model's graphs share one by default; pass the same Scratch to graphs of different models to share
across them. It grows to the largest graph attached to it; graphs using one Scratch take turns.
Give graphs a Scratch each to run them at the same time (from threads or streams).

| Member | Meaning |
|---|---|
| `Scratch.create()` | a new, empty Scratch |
| `size` | bytes allocated so far (0 before the first run) |

## Arrays in BPU memory

BPU memory is ordinary memory the CPU maps: a numpy array can live in it, be written in place by
numpy or OpenCV, and be bound to a graph without a copy.

| Function | Meaning |
|---|---|
| `bpurt.empty(shape, dtype=np.uint8)` | a new C-ordered array in BPU memory of its own (zero-filled) |
| `bpurt.empty_for(tensor)` | a new array laid out exactly as a graph's `TensorInfo` (its strides, row padding included); `bind_input` / `bind_output` take it as it is. `ValueError` for a tensor whose strides are given at run time — use `empty()` and bind it, which sets the strides from the array |
| `bpurt.buffer_of(a)` | `(Buffer, offset)` of the BPU memory `a` lies in (its lowest byte at `offset`); `ValueError` for an array in ordinary memory, one that runs past its buffer, or one with negative strides |
| `bpurt.clean(a)` | write the CPU caches over `a` back (after the CPU wrote it) |
| `bpurt.invalidate(a)` | drop the CPU cache lines over `a` (after the BPU wrote it) |

```python
import cv2

a = bpurt.empty((480, 640, 3), np.uint8)
cv2.resize(frame, (640, 480), dst=a)        # OpenCV writes BPU memory in place
roi = a[20:70, 10:110]                      # views share the memory; buffer_of finds it
b, off = bpurt.buffer_of(roi)

x = bpurt.empty_for(g.inputs[0])            # laid out as the input
x[...] = data
g.bind_input(0, x)
g.run()                                     # cleans the inputs first
```

## Image inputs (strides given at run time)

A graph compiled for NV12 takes the luma plane `[1, H, W, 1]` and the chroma plane `[1, H/2, W/2, 2]`
(`u8`) as two inputs whose row and batch strides are left to the caller (`-1` in
`TensorInfo.strides`), so a frame can be used where a decoder or camera put it.

- **`set_input_strides(i, strides)`** — all strides, outermost first, e.g.
  `[pitch * H, pitch, 1, 1]` and `[uv_pitch * H // 2, uv_pitch, 2, 1]`. Each stride given is a
  multiple of `TensorInfo.alignment` (32 bytes in files for the S100 / S100P, 64 for the S600); a
  row stride is at least the bytes of a row and at most 4 MiB; the batch stride is at least rows ×
  row stride. The bound memory then holds batch stride × batch bytes. Takes effect at the next run,
  which checks that the bound buffer is large enough. `bpurt.Error` for strides that break a rule;
  for an input with fixed strides, only those strides are accepted.
- **`input_strides(i)`** — the strides input `i` runs with. Until set, an image input uses the
  tightest ones (row bytes rounded up to the alignment).

The padding is never read: outputs are the same for every stride when the pixels are.

```python
n, h, w, c = g.inputs[0].dims                       # the luma plane, e.g. [1, 640, 640, 1]
pitch = 704                                         # >= w * c, a multiple of g.inputs[0].alignment
g.set_input_strides(0, [pitch * h, pitch, c, 1])
g.bind_input(0, bpurt.Buffer.create(pitch * h))
np.copyto(g.input(0), y_plane)                      # the view has the padded rows

frame = bpurt.empty((h, w + 64, 1), np.uint8)       # or: the plane a view of a wider frame
g.bind_input(0, frame[:, :w, :])                    # (rows of 704 bytes); strides from the array
```

## Streams and events

Ordered, asynchronous work for the BPU and the CPU, in the manner of CUDA streams. A stream is a
queue the caller fills and a thread of the stream's own empties, in order; every call returns at
once.

```python
s = bpurt.Stream(priority=-1, name="")
```

| Member | Meaning |
|---|---|
| `launch(graph, inputs=None, outputs=None, strides=None, clean_inputs=False, invalidate_outputs=True, invalidate=None)` | run `graph` after the work queued before. `inputs` / `outputs` bind buffers first: `{index: Buffer}` or `{index: (Buffer, offset)}`, or a sequence of `(index, Buffer[, offset])`. `strides`: `{index: [strides]}` for image inputs. The rest as in `Graph.run` |
| `host(fn)` | call `fn()` on the stream's thread after the work queued before, with the GIL held. An exception fails the stream (as `bpurt.Error`, with its message). It may queue more work, but must not wait for this stream |
| `record(event)` | the event completes once the work queued before it is done |
| `wait(event)` | hold the work queued after this until `event` (as last recorded, on any stream) is complete; an event never recorded: no wait |
| `synchronize()` | block until everything queued is done; raise the first failure since the last call |
| `query()` | is everything queued done? |
| `name` | the name given |
| `close()` | finish the queued work (a failure nobody collected is dropped) and let go of the graphs held; the object stays usable, as a stream with default options |

`priority` (≥ 0) is the libbpu priority every graph launched here runs with; `-1` keeps each graph's
own. The stream holds the graphs launched on it until `synchronize()` or `close()`.

```python
e = bpurt.Event()
```

| Member | Meaning |
|---|---|
| `query()` | has the stream reached the last `record()` of this event? An event never recorded counts as complete |
| `synchronize()` | block until it has; `bpurt.Error` if the work before it failed |
| `failed` | did the work before it fail? (`False` until it completes) |
| `Event.elapsed_ms(start, end)` | milliseconds between two completed events, by the host clock when each was reached; `bpurt.Error` if either was not recorded or not reached yet |

Rules:

- A graph launched on a stream belongs to that stream until the launch has finished: do not call
  anything on it, nor launch it on another stream, before then (wait for an event recorded after
  the launch, or synchronize the stream).
- Graphs sharing a Scratch (by default, the graphs of one model) take turns even on different
  streams; give them separate Scratches to run them at the same time. Graphs that use the S600's
  on-chip L2 memory (files compiled with `max_l2m_size`) take turns with each other whatever their
  Scratch: a process has one L2M.
- Write an input, then clean it (or pass `clean_inputs=True`), before the launch that reads it runs.
- Failures are sticky: once a launch or a host function fails, the stream skips its later launches
  and host functions, marks the events it records as failed, and `synchronize()` raises the first
  failure — after which the stream is usable again. A stream that waits on a failed event fails too.

```python
s = bpurt.Stream(name="cam")
done = bpurt.Event()
for k, frame in enumerate(frames):              # each frame: its own input and output Buffers
    s.launch(g, inputs={0: frame.inp}, outputs={0: frame.out}, clean_inputs=True)
    s.host(lambda k=k: results.append(k))
s.record(done)
s.synchronize()                                 # raises if anything failed
```

## Several cores (S600)

Graphs compiled for several cores take cores 0..n-1 by themselves. A graph compiled for one core
runs on `core`. To use all four cores, make one graph per core, each with its own `Scratch`, and run
them from separate threads or streams; or give each `core=bpurt.ANY_CORE`, and every run goes to the
core with the fewest runs of this process in flight (ties taken in turn). `last_run["core"]` says
where a run went. On a board with one core, `ANY_CORE` is core 0.

```python
m = bpurt.Model.open("yolo11n.hbm")
graphs = [bpurt.Graph(m, core=bpurt.ANY_CORE, scratch=bpurt.Scratch.create()) for _ in range(8)]
# run each from its own thread or stream; they spread over the cores by themselves
```

## Device, memory and load

These read files only — /proc, sysfs, the device tree: nothing is allocated, nothing submitted.

- **`bpurt.device() -> dict`** — `board` (the device-tree model name), `cores` (BPU cores) and
  `marches` (the code bpurt runs here: `["nash-m", "nash-e"]` on one core, `["nash-p"]` on four).
- **`bpurt.bpu_memory() -> dict`** — BPU memory: the ION regions the device tree reserves and what
  processes hold of them, summed from the dma-bufs each process holds (`/proc/<pid>/fdinfo`,
  `/proc/<pid>/maps`). A few milliseconds.

  | Key | Meaning |
  |---|---|
  | `regions` | `[{"name", "size"}]`, every ION region in device-tree order |
  | `capacity` | the regions BPU memory comes from (on-chip SRAM excluded) |
  | `largest_region` | the largest region cached memory comes from; where one allocation cannot span regions (S600), no graph larger than this can load |
  | `spans_regions` | one allocation may be pieced together from several regions (S100 / S100P) |
  | `used`, `free` | held by the processes listed, each buffer once; `capacity - used` (an upper bound) |
  | `users` | `[{"pid", "name", "user", "bytes", "buffers", "uses_bpu"}]`, largest first; `uses_bpu`: has a BPU device open |
  | `complete` | every process could be inspected (true when run as root) |

  Not seen: buffers a kernel driver holds for itself (camera and codec pipelines), and — unless
  running as root — other users' processes. Hence `free` is an upper bound.
- **`bpurt.bpu_memory_of(pid) -> int`** — the ION bytes one process holds (shared buffers count in
  full). Exact for the process itself: what a model took is the difference before and after loading.
- **`bpurt.bpu_status() -> dict`** — `board`, `load` (all cores, percent), `temp_c` (the BPU's
  thermal sensor, or `None`) and `cores`: `[{"index", "load", "queue_free", "power", "freq",
  "governor"}]` — load in percent averaged by the driver over about the last second, free slots in
  the core's hardware queue, `"active"` or `"suspended"`, the frequency the governor last set (Hz),
  and the devfreq governor. `-1`, `0` or `""` where the board does not say.
- **`bpurt.allocated_bytes() -> int`** — BPU memory this process holds through bpurt (models,
  buffers, scratch, descriptors).

Do not find free memory by allocating until an allocation fails: that makes other processes'
allocations fail meanwhile, and ION's error path for a failed multi-region allocation can crash the
kernel. `bputop` shows the same figures interactively.

## Timeline

A timeline in the Chrome trace event format, for Perfetto (ui.perfetto.dev) or chrome://tracing:
every graph run, every BPU node on a track per core, every run of CPU nodes named by its operators,
stream host functions and waits.

| Function | Meaning |
|---|---|
| `bpurt.trace_start(path)` | start recording (a trace in progress is written first) |
| `bpurt.trace_stop()` | write the file and stop; nothing when not recording; `bpurt.Error` if the file cannot be written |
| `bpurt.tracing()` | recording now? |

`BPURT_TRACE=file.json` traces the whole process, written at exit. BPU times are what the host saw,
queueing behind other work on the core included.

## Priority

- **`Graph.priority`** (read and write; also `Graph(priority=...)`) — the libbpu task priority,
  applied from the next run: 0 is the lowest, larger values are taken from the queue first. The
  driver keeps 8 levels and the hardware 3, so values above 2 do not overtake 2 inside the BPU.
  Nodes compiled for several cores, of graphs on different `Scratch`es, may be on the BPU together
  at one priority; one at another priority waits until this process has none in flight, and never
  overtakes them.
- **`bpurt.priority_from_ucp(ucp_priority) -> int`** — the libbpu priority for a hobot UCP priority
  (0..255), as libdnn maps it: 255 → 2, 254 → 1, anything below → 0.

## Matrix multiply (bpurt.ops)

`bpurt.ops` multiplies int8 matrices on the BPU's tensor engine; every element of the result is the
exact int32 sum. The BPU half is a pack of tile graphs compiled offline and installed with the
package (there is no compiler on the board); any size is served by tiling, and sizes the BPU would
not win run on the CPU (the int8 dot product, every core). Only on the RDK S100 / S100P: the S600's
tensor engine does not keep int32 sums exact, so there every call runs on the CPU.

```python
import numpy as np, bpurt
a = np.random.randint(-128, 128, (2048, 2048), np.int8)
b = np.random.randint(-128, 128, (2048, 2048), np.int8)
c = bpurt.ops.gemm_s8(a, b)                  # int32; equal to a.astype(np.int64) @ b
bpurt.ops.last()                             # {'device': 'bpu', 'tile': 'gemm_s8s32_1024x2048x1024', ...}
```

- **`bpurt.ops.gemm_s8(a, b, out=None, device="auto", threads=0) -> np.ndarray`** — `a @ b` for an
  int8 `M × K` `a` and `K × N` `b`: an int32 `M × N` array. Exact up to K = 131071; past it the sums
  wrap modulo 2^32 (on both devices). `device`: `"auto"` (the faster one, by the estimate),
  `"bpu"` (`bpurt.Error` without the pack) or `"cpu"`. `out`: an int32 `M × N` array to write
  into. `threads`: CPU threads, 0 for `BPURT_CPU_THREADS` or else every core (at most 16). Arrays in
  ordinary or BPU memory alike; rows must be contiguous (other layouts are copied first). Releases
  the GIL; calls from several threads take turns on the BPU.
- **`bpurt.ops.last() -> dict`** — what this thread's last call did: `device`, `tile` (the tile
  graph), `launches`, `estimate_ms`, `total_ms`, `bpu_ms`, and where the rest went: `stage_ms`
  (copying `a` and `b` into BPU memory), `store_ms` (copying tiles into the result), `wait_ms`.
- **`bpurt.ops.estimate(m, k, n, threads=0) -> dict`** — the estimate `"auto"` decides on, without
  running: `bpu_ms` (`inf` without the pack), `cpu_ms`, `tile`, `launches`.
- **`bpurt.ops.kernels() -> dict`** — the pack: `found`, `path`, `march`, `bytes`, `tiles`
  (`graph`, `m`, `k`, `n`, `ms` — one run, as measured when the pack was made) and `why_not` when
  it is missing. Looked for in `$BPURT_OPS_DIR`, then `<libdir>/../share/bpurt/ops`.
- **`bpurt.ops.release_buffers()`** — free the BPU memory kept between calls.

On an RDK S100P (median, six CPU threads, random int8, `bpurt.ops` against numpy on the same board):

| M × K × N | CPU, 6 threads | BPU | |
|---|---|---|---|
| 384 × 384 × 384 | 0.20 ms | 0.26 ms | the CPU is used |
| 512 × 512 × 512 | 0.47 ms | **0.29 ms** | 1.6× |
| 1024 × 1024 × 1024 | 3.30 ms | **0.68 ms** | 4.8× |
| 2048 × 2048 × 2048 | 24.9 ms | **2.33 ms** | 10.7× |
| 4096 × 4096 × 4096 | 196 ms | **13.7 ms** | 14.3× |
| 32 × 4096 × 4096 | 7.07 ms | **1.65 ms** | 4.3× |
| 128 × 4096 × 4096 | 11.6 ms | **1.71 ms** | 6.8× |
| 512 × 4096 × 4096 | 29.5 ms | **2.82 ms** | 10.4× |
| 4096 × 4096 × 128 | 7.38 ms | **1.45 ms** | 5.1× |
| 4096 × 256 × 4096 | 23.1 ms | **4.90 ms** | 4.7× |

Against numpy on the same board (Python, median; numpy's float32 matmul goes through its BLAS and is
exact only while every sum stays below 2^24, its int32 matmul has no BLAS):

| M × K × N | numpy int32 `@` | numpy float32 `@` | `bpurt.ops`, CPU | `bpurt.ops`, BPU |
|---|---|---|---|---|
| 512³ | 331 ms | 1.74 ms | 0.49 ms | **0.36 ms** |
| 1024³ | 4956 ms | 12.6 ms | 3.35 ms | **0.76 ms** |
| 2048³ | — | 96.6 ms | 25.0 ms | **2.34 ms** |
| 4096³ | — | 765 ms | 201 ms | **17.1 ms** |

## Environment variables

| Variable | Effect |
|---|---|
| `BPURT_TRACE=file.json` | record the whole process's timeline, written at exit |
| `BPURT_TRACE_MAX=n` | the most events a timeline records (default 2,000,000; noted in the file when reached) |
| `BPURT_CPU_THREADS=n` | threads for CPU nodes when `cpu_threads` is 0 (at most 16); also for `bpurt.ops` when `threads` is 0 |
| `BPURT_OPS_DIR=dir` | where `bpurt.ops` looks for its kernel pack before `<libdir>/../share/bpurt/ops` |
| `BPURT_REFUSE=a.hbm:b.hbm` | refuse the files listed (by real path) with the reason "listed in BPURT_REFUSE", to test a program's way around a file bpurt cannot run |
| `BPURT_TASK_RING=1` | every graph holds one BPU task per core instead of one per node and core: fewer of the board's 1022 task ids held, about 9 µs more per node and core. Unset, a graph falls back to it by itself when the board has too few ids left |

## What the Python package leaves out

The C++ library has a few things the Python package does not:

- `Buffer::wrap()` (memory from the vendor's hb_mem allocators) and `ExternalMemory`;
- `shutdown()` — it runs by itself at process exit;
- a timeout per run on `submit()` (`run(timeout_ms=...)` has it) and on `Stream.launch()`;
- `min_freq` / `max_freq` of each core in `bpu_status()` (`bputop --json` prints them);
- `bpurt/opencv.h` and `bpurt/dnn_compat.h`, which are C++ headers; in Python, OpenCV writes arrays
  from `bpurt.empty()` in place (`dst=`).
