# bpurt — a BPU graph runtime for RDK: `.hbm` models through libbpu alone

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![C++](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)](CMakeLists.txt)
[![Python](https://img.shields.io/badge/python-3.9%E2%80%933.14-3776AB.svg)](python/)
[![Platform](https://img.shields.io/badge/platform-RDK%20S100%20%2F%20S100P%20%2F%20S600%20(aarch64)-0A7BBB.svg)](#requirements)
[![Version](https://img.shields.io/badge/version-0.3.1-informational.svg)](CHANGELOG.md)

**English** | [简体中文](README.md)

> ### Run compiled BPU models on RDK S100 / S100P / S600, bit for bit what the official runtime gives.
> It parses the model file, builds the BPU tasks and computes the CPU nodes itself, and talks
> to nothing but libbpu, the board's own driver library.
> **The same `.hbm`, the same output bytes; faster CPU nodes, less BPU memory.**

```python
import bpurt

m = bpurt.Model.open("model.hbm")
g = bpurt.Graph(m)                 # the file's first graph, or Graph(m, "name")
outs = g(x)                        # numpy arrays in input order: copied in, run, copied out
print(g.last_run)                  # total_ms, bpu_ms, cpu_ms, core, ...
```

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge bpurt
```

Install on the board and run — no compiler, no SDK to add: bpurt uses only the libbpu that ships
with the board's OS image.

**Jump to:**
[Why bpurt](#why-bpurt) ·
[Relation to the official runtime](#relation-to-the-official-runtime) ·
[Architecture](#architecture) ·
[Quickstart](#quickstart) ·
[Use](#use) ·
[What it runs](#what-it-runs) ·
[Benchmarks](#benchmarks) ·
[Documentation](#documentation) ·
[Build from source](#build-from-source) ·
[Tests](#tests) ·
[Contributing](#contributing)

## Why bpurt

The official runtime runs an `.hbm` through three of the vendor's binary libraries — libdnn (the
hbDNN API), libhbrt4 (reads the file and organises the graph) and libhbtl (the CPU operators) —
before it reaches libbpu, the driver library. bpurt replaces those three with its own open code
and keeps only libbpu's public header. Its acceptance line is a single one: every output is the
bytes libdnn gives.

- **Bit-identical, and checkable** — the reference is the vendor runtime, libdnn. On an S100P, a
  77-file regression set gives every output of every graph byte for byte; every model file on that
  board the vendor runtime runs, bpurt runs too (nash-p files need an S600). The comparison programs are
  in the repository (see [Tests](#tests)).
- **Much faster CPU nodes** — the nodes the compiler leaves on the CPU run on bpurt's own NEON
  kernels, bit-identical to the vendor's. The vendor's LayerNorm, Linear and block-quantized
  MatMul are scalar reference code; bpurt's are 6–16x faster: an OSNet with InstanceNorm, whole
  model, 80.9 → 8.4 ms; SigLIP variants 2.3–2.4x (15x where f16 Linear runs on the CPU).
- **Less BPU memory** — a file is copied into BPU memory once, and the graphs of one file (an
  LLM's decode and prefill) share its weights. Qwen3.5-4B through BLLM on an S600: BPU memory
  17711 → 13476 MiB (−24%).
- **A programming model in the manner of CUDA** — Buffer, Model, Graph, Stream, Event;
  `submit()` / `wait()` let the CPU prepare the next frame while the BPU runs this one; the S600's
  four cores work like several GPUs, one graph and one stream per core, or are left to
  `kAnyCore`.
- **Zero copy** — a decoder's or the camera's frames (memory from the vendor's hb_mem
  allocators) are bound to a graph as they are with `Buffer::wrap()`; a `cv::Mat` or a numpy
  array can live in BPU memory, written in place by OpenCV and read in place by the graph.
- **A small BLAS** — `bpurt::ops` multiplies int8 matrices of any size on the tensor engine, every
  element the exact int32 sum: 2048³ in 2.3 ms, 10.7x the CPU kernel on six cores and 41x numpy's float32 matmul; from 512³ on the BPU is the faster. The board cannot compile, so it uses a pack of tile graphs
  compiled offline and installed with the library.
- **Tools** — `bpurt-run` describes a model and times it; `bputop` shows the BPU's load, memory
  and the processes holding it; `BPURT_TRACE` records a timeline for Perfetto.
- **No guessing** — anything it does not recognise is refused at load, with the reason;
  `Model::describe()` says whether each graph can run without loading the file. BCDL and BLLM
  use that to send single files back to the vendor runtime.
- **Coexists with libdnn** — both keep working in the same process.

## Relation to the official runtime

bpurt replaces the top three layers of the vendor runtime, not the driver: BPU tasks are still
submitted by the board's own libbpu, and models are still the `.hbm` files the vendor toolchains
(`hb_compile`, the vendor's LLM toolchain) produce — nothing is converted again. The official
runtime is bpurt's reference, and the fallback of the programs built on it.

| | Official runtime (libdnn / hbDNN) | bpurt |
|---|---|---|
| Made of | libdnn → libhbrt4 + libhbtl → libbpu, the vendor's binary libraries | its own open C++17 code → libbpu (its public header only) |
| Model files | `.hbm` from `hb_compile` and the vendor's LLM toolchain | the same files, not converted again |
| Outputs | the reference | byte for byte the reference |
| CPU nodes | the vendor's kernels; LayerNorm, Linear and block-quantized MatMul are scalar reference code | its own NEON kernels, bit-identical; 6–16x faster on those |
| Interface | a C API (`hbDNNInferV2` + hbUCP tasks) | C++17 RAII classes + a Python package (numpy views) |
| Asynchrony | submit and wait for UCP tasks | `submit()` / `wait()`; streams and events in the manner of CUDA |
| S600 cores | the task is bound to a core before each run; "any core" lets UCP choose | `GraphOptions::core`, or `kAnyCore`: each run goes to this process's least busy core |
| S600 on-chip L2 memory (L2M) | `HB_DNN_USER_DEFINED_L2M_SIZES` must split it per core before the runtime starts; held until the process ends | taken from the SRAM heap when a graph needs it, laid out as the vendor runtime lays it out, given back when the last graph using it goes; nothing to set |
| Tools | `hrt_model_exec` | `bpurt-run`, `bputop`, a Perfetto timeline |
| A file it does not know | — | refused at load, with the reason |

In one line: **the official runtime is the reference and the fallback; bpurt runs the same files,
gives the same bytes, and needs only the driver library.**

[BCDL](https://github.com/ruisv/bcdl) (vision and speech) and [BLLM](https://github.com/ruisv/bllm)
(LLM / VLM) run their models on bpurt by default, and files bpurt refuses on libdnn. A process maps
one libbpurt, so the two can share it in one process.

## Architecture

```
            your program · BCDL · BLLM (C++ / Python)
                              ↓
   ┌──────────────────────────────────────────────────────┐
   │  bpurt (libbpurt.so, one copy per process)           │
   │  Model · Graph · Buffer · Scratch · Stream · Event   │
   │  .hbm reader · task descriptors · CPU kernels ·      │
   │  SPU calls · timeline                                │
   └──────────────────────────────────────────────────────┘
                              ↓
      libbpu — the board's user-space BPU driver library (/usr/hobot/lib)
                              ↓
           BPU "Nash" (with the SPU, its RISC-V core)
```

The vendor's path is libdnn → libhbrt4 / libhbtl → libbpu. bpurt never creates a libhbrt4
instance, which is why it can share a process with libdnn. A run goes in three steps:

1. **Load** (`Model::open`): read the `.hbm` — an ELF holding a FlatBuffers table that describes
   the graphs, tensors, nodes and memory spaces, the BPU instructions, the constants and, where a
   node calls it, SPU code — copy the whole file into BPU memory once and relocate it. A file that
   needs more than 1 GiB of BPU memory is loaded as two blocks: its constants and the rest.
2. **Build** (`Graph`): every BPU node becomes a libbpu task descriptor, byte for byte the one the
   vendor runtime builds for the same task; every CPU node gets its bpurt kernel. Anything not
   recognised has been refused by then.
3. **Run** (`run()`, or `submit()` + `wait()`): the configured tasks are only resubmitted; the CPU
   nodes between BPU segments run in the process. When a binding or an image stride changes, only
   the affected fields of the affected descriptors are rewritten.

bpurt is a shared library, and has to be: a process must hold one copy of it, which owns the BPU
core handle, the record of all BPU memory and the turn-taking between multi-core graphs. At a
normal exit (`std::atexit`) it releases every libbpu resource itself rather than leave that to the
driver.

Repository layout:

```
include/bpurt/  public headers: runtime.h · stream.h · status.h · trace.h (bpurt.h includes these four)
                opencv.h (header-only) · dnn_compat.h (header-only)
src/            hbm_file (.hbm reader) · descriptor (task descriptors) · bpu (libbpu calls, resource registry)
                model · graph · image (strides given at run time) · spu (SPU calls)
                cpu_kernels · cpu_nn · cpu_nodes · cpu/ (CPU kernels) · stream · trace · status
python/         nanobind bindings (_bpurt) + the bpurt package (numpy views, arrays in BPU memory)
tools/          bpurt-run · bputop
tests/          board tests: byte comparison with libdnn, streams, cores, reset, OpenCV, CPU kernels, Python
cmake/          find_package(bpurt) config, pkg-config, the version.h template
```

## Quickstart

### 1. Install (one minute)

Prebuilt **linux-aarch64** packages (Python 3.9–3.14) are on a conda channel, so there is nothing
to compile on the board:

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge bpurt
python -c "import bpurt; print(bpurt.__version__, bpurt.device())"
# pin it: conda install ... "bpurt=0.3.1"
```

| Package | Contents |
|---|---|
| **bpurt** | the Python package `bpurt` (one build per Python 3.9–3.14); depends on libbpurt |
| **libbpurt** | the C++ library: `libbpurt.so`, the public headers, the CMake config for `find_package(bpurt)` and the pkg-config file |

The command-line tools `bpurt-run` and `bputop` come with them. For C++ alone, the library is
enough:

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge libbpurt
```

> libbpu is not in the packages: bpurt uses the one in the board's OS image (`/usr/hobot/lib`), so
> it always matches the board's firmware and BPU, and one package serves the S100, S100P and S600.

### 2. Get a model (one minute)

Any `.hbm` the official runtime runs on the board is worth a try. Common sources:

- the sample models in the board's OS image;
- the precompiled models in D-Robotics' **`rdk_model_zoo`**;
- BCDL's models on Hugging Face, [`ruisv/bcdl-*`](https://huggingface.co/ruisv), and BLLM's
  model packages;
- your own, converted with `hb_compile` from the OpenExplorer toolchain (recipes in
  [bcdl-model-zoo](https://github.com/ruisv/bcdl-model-zoo)).

A file is compiled for one BPU architecture (march): nash-m or nash-e for the S100 / S100P,
nash-p for the S600. See whether it runs on this board first (nothing is loaded into BPU memory):

```bash
bpurt-run info model.hbm
```

### 3. Run (one minute)

```bash
bpurt-run perf model.hbm --iters 200   # random inputs: latency (min / median) and throughput
```

In Python, the code at the top of this page is the whole program; for C++ see [Use](#use). To
link with CMake:

```cmake
find_package(bpurt 0.3 CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE bpurt::bpurt)
```

or with pkg-config: `pkg-config --cflags --libs bpurt`.

## Use

Every call is in the [C++ API reference](docs/CPP_API.md) and the
[Python API reference](docs/API.md).

### C++

```cpp
#include <bpurt/bpurt.h>

auto model = bpurt::Model::open("yolo.hbm");
bpurt::Graph g(model, model->graphNames()[0]);

std::memcpy(g.inputData(0), pixels, g.input(0).byte_size);
bpurt::RunOptions o;
o.clean_inputs = true;   // write the CPU's input back to memory
g.run(o);                // outputs are invalidated: read them
const float* out = static_cast<const float*>(g.outputData(0));
```

When a run fails on the BPU (say it exceeds `GraphOptions::timeout_ms` or
`RunOptions::timeout_ms`), the graph is marked `broken()` and refuses to run; `g.reset()` frees the
cancelled BPU tasks and the graph runs again, with no need to build it anew.

Inputs and outputs live in `bpurt::Buffer`s. `Buffer::create()` allocates through libbpu.
`Buffer::wrap()` uses memory from the vendor's hb_mem allocators without copying it: UCP, a
decoder's or the camera's frames. One Buffer can be bound to an output of one graph and an input
of another, which is how an LLM's decode and prefill pass their caches back and forth.

### Python

```python
import bpurt, numpy as np

m = bpurt.Model.open("yolo.hbm")
g = bpurt.Graph(m)                 # the file's first graph, or Graph(m, "name")
outs = g(y, uv)                    # copy inputs in, run, copy outputs out

np.copyto(g.input(0), y)           # or write the input view directly (no copy)
g.run()                            # cleans inputs first, invalidates outputs after
boxes = g.output(0)                # and read the output view
```

- `g.input(i)` / `g.output(i)` are numpy views straight onto BPU memory, laid out with the
  tensor's own strides.
- `bpurt.empty(shape, dtype)` makes a numpy array in BPU memory, `bpurt.empty_for(g.inputs[i])`
  one laid out as a given tensor (row padding included). numpy and OpenCV
  (`cv2.resize(src, size, dst=a)`) write it in place, and `g.bind_input(i, a)` hands it to the
  graph without a copy; for image inputs whose strides are given at run time, they are taken from
  the array.
- `bpurt.Stream`, `bpurt.Event`, `bpurt.bpu_memory()` and `bpurt.trace_start()` match their C++
  counterparts.
- Calls that wait for the BPU release the GIL.

Built from source, the package is built whenever a Python with nanobind is found: use it from the
build tree with `PYTHONPATH=build/python`; installed, it is in
`<prefix>/lib/pythonX.Y/site-packages/bpurt`.

### Streams and events

```cpp
bpurt::Stream s;
bpurt::Event done;
bpurt::LaunchArgs a;
a.inputs = {{0, frame}};        // the input buffer for this run
a.run.clean_inputs = true;
s.launch(g, a);                 // runs after the work queued before it
s.host([&] { postprocess(g.outputData(0)); });   // then this, on the stream's thread
s.record(done);
// ... the host carries on
s.synchronize();                // waits; throws if anything failed
```

- Work on one stream runs in order. Different streams run concurrently; events order and time
  work across them.
- Failures are sticky: later work is skipped, events recorded are marked failed, and
  `synchronize()` throws once, after which the stream is usable again.
- Graphs sharing a Scratch (by default, the graphs of one model) take turns even on different
  streams; give them a Scratch each to run them at the same time.
- The full rules are in `include/bpurt/stream.h` and the
  [C++ API reference](docs/CPP_API.md#streams-and-events).

### Sharing memory with OpenCV

BPU memory is ordinary memory the CPU maps, so a `cv::Mat` can live in it: OpenCV writes the pixels
in place and the graph reads the same bytes, with no copy in between (`include/bpurt/opencv.h`,
header-only; bpurt itself does not link OpenCV; OpenCV 4 and 5 both work).

```cpp
#include <opencv2/imgproc.hpp>
#include <bpurt/opencv.h>

cv::Mat y = bpurt::cv::matFor(g.input(0));    // laid out as the input tensor, row padding included
cv::Mat uv = bpurt::cv::matFor(g.input(1));
i420.rowRange(0, h).copyTo(y);                // OpenCV writes BPU memory directly
cv::merge(std::vector<cv::Mat>{u, v}, uv);
bpurt::cv::bindInput(g, 0, y);                // the graph reads those bytes; strides given at run time come from the Mat's step
bpurt::cv::bindInput(g, 1, uv);
g.run(o);                                     // o.clean_inputs = true: write the CPU caches back first
```

- `bpurt::cv::allocator()` is a `cv::MatAllocator` whose Mats all live in BPU memory; after
  `cv::Mat::setDefaultAllocator(bpurt::cv::allocator())`, so do the Mats OpenCV makes (e.g.
  `cv::resize`'s output).
- `bpurt::cv::bufferOf(m)` finds the Buffer and offset of a Mat (ROIs included); underneath is
  `Buffer::containing(p)`, which finds the Buffer of any CPU address inside one.
- The one thing to mind is the CPU cache: `clean` after the CPU wrote and before the BPU reads,
  `invalidate` after the BPU wrote and before the CPU reads (`run()` does both for the tensors
  bound to the graph, as `RunOptions` says).

### Matrix multiply: bpurt::ops

```cpp
#include <bpurt/ops.h>
bpurt::ops::gemmS8S32(M, N, K, A, lda, B, ldb, C, ldc);   // int8 x int8 -> exact int32
```

```python
c = bpurt.ops.gemm_s8(a, b)          # numpy int8 -> int32; bpurt.ops.last() says where it ran and how long it took
```

The board has no compiler, so the BPU half is 32 tile graphs compiled offline (`ops/gemm_nashm.hbm`,
1 MB, installed in `<prefix>/share/bpurt/ops`). Any M × K × N is served by tiling: A and B are copied
into BPU memory block by block (zero-padded), the tiles run back to back on the BPU while the CPU
copies finished ones into C, and the sums over K past the largest tile are added on the CPU. Sizes
the BPU would not win run on the CPU (an int8 dot-product kernel on every core); `Auto` picks the
faster one from the tiles' measured times. Every element is the exact sum, on either device. Only
on the S100 / S100P: the S600's tensor engine keeps about 16 significant bits once a sum passes
2^16, so it cannot give exact results, and every call there runs on the CPU. Numbers are under
[Benchmarks](#benchmarks).

### Several cores (S600)

Graphs compiled for several cores take cores 0..n-1 by themselves. A graph compiled for one core
runs on the core `GraphOptions::core` names (`Graph(m, core=2)` in Python). To use all four cores,
make one Graph per core, each with its own Scratch and stream, as with several GPUs under CUDA. On
cores 1–3, the task descriptors are byte-identical to the ones the vendor runtime builds for the
same core.

The core can also be left open: with `GraphOptions::core = bpurt::kAnyCore` (in Python
`core=bpurt.ANY_CORE`) a graph keeps tasks for every core, and each run goes to the core with the
least work of this process in flight; `lastRun().core` says which. Several such graphs, each with
its own Scratch, run from threads or streams spread themselves over the cores.
`bpurt-run perf --cores 4 --any` measures it. The numbers are under [Benchmarks](#benchmarks).

### Timeline (profiler)

```bash
BPURT_TRACE=trace.json ./my_app     # written when the process exits
```

Open it in Perfetto (ui.perfetto.dev) or chrome://tracing to see:

- every graph run;
- every BPU node, on a track per core;
- every run of CPU nodes, named by its operators;
- stream host functions and waits.

In code, `bpurt::traceStart(path)` / `traceStop()` record just a part. BPU times are what the host
saw, queueing behind other work on the core included. Off, tracing costs one relaxed atomic load
per step.

### Command line: bpurt-run

```bash
bpurt-run info model.hbm               # each graph's inputs, outputs, CPU operators, whether it runs here (no load)
bpurt-run perf model.hbm --iters 200   # random inputs: latency (min/median) and throughput
bpurt-run perf model.hbm --cores 4     # S600: one copy of the graph and one stream per core
bpurt-run perf model.hbm --cores 4 --any   # copies not placed: each run goes to the least busy core
```

`perf` also takes `--graph NAME`, `--warmup N`, `--threads N` (threads for CPU nodes) and
`--trace FILE`.

### Memory and load: bputop

`bpurt::bpuMemory()` and `bpurt::bpuStatus()` read /proc and sysfs and allocate nothing. `bputop`,
a BPU monitor in the manner of nvtop, is built on them:

```bash
bputop            # interactive: q quits, s changes the sort, +/- the interval, h help
bputop --once     # print once
bputop --json     # machine-readable
sudo bputop       # every process's BPU memory (a regular user sees only their own processes)
```

Do not find the free BPU memory by allocating until an allocation fails: that makes other
processes' allocations fail meanwhile, and ION's error path for a failed multi-region allocation
can crash the kernel.

### Environment variables

| Variable | Effect |
|---|---|
| `BPURT_TRACE=file.json` | record the whole process's timeline, written at exit |
| `BPURT_TRACE_MAX=n` | the most events a timeline records (default 2,000,000; noted in the file when reached) |
| `BPURT_CPU_THREADS=n` | threads for CPU nodes, the caller included (at most 16); `GraphOptions::cpu_threads` comes first |
| `BPURT_REFUSE=a.hbm:b.hbm` | refuse the files listed (compared by real path), to test how a program copes with a file bpurt cannot run |
| `BPURT_TASK_RING=1` | every graph holds one BPU task per core and points it at each node's descriptor as the node is submitted: fewer task ids held (1022 on a board, shared by every process), about 9 µs more per node and core. Unset, each node keeps a task of its own, and a graph falls back to this when the board has too few ids left |
| `BPURT_OPS_DIR=dir` | where `bpurt::ops` looks for its kernel pack (`gemm_<march>.hbm`) before `<libdir>/../share/bpurt/ops` |

## What it runs

| Board | Files | Notes |
|---|---|---|
| S100P, S100 (1 BPU core) | nash-m, nash-e | |
| S600 (4 BPU cores) | nash-p | including graphs compiled for several cores, and with L2M (`max_l2m_size`) |

- **CPU operators**:
  - MatMul (f32; 2-D, or with leading dimensions folded into one batch, batch broadcast
    allowed), Linear (f32, f16), LayerNorm and LayerNormNoAffine (f32, f16, over any axes);
  - quantize / dequantize, the per-row dynamic BlockQuantize and the int8
    BlockQuantizedTransRhsMatmul;
  - Sort (f32, f16, s8, s16, s32, s64, along any axis; equal values, ±0 and NaNs end up where
    the vendor's kernel puts them);
  - Cast, ReduceSum, Softmax, Resize2dBilinearNHWC, Greater, ScatterND, GatherND, and nodes that
    only re-view bytes.

  Every kernel gives the vendor's own kernel's results bit for bit; where the vendor's kernel
  would read or write out of bounds (an index out of range), bpurt throws `bpurt::Error`. f32
  MatMul has two algorithms, chosen with `GraphOptions::matmul`: `Stock` (the default) is
  bit-identical to the vendor's kernel; `Fused` uses fused multiply-adds, is faster, and is what
  BLLM's CPU plugin for the vendor runtime computes.
- **Image inputs**: the luma and chroma planes of NV12, with row strides given at run time, so a
  frame can be used where a decoder or the camera put it. Files for the S100 / S100P need 32-byte
  alignment, files for the S600 need 64.
- **Quantised tensors**: the s16 inputs, caches and logits from the vendor's LLM toolchain, with
  the scales libdnn gives.
- **SPU calls**: BPU nodes that call code on the SPU, the RISC-V core inside the BPU (where the
  compiler puts TopK, and Sort in files from toolchain 4.4.8; from 4.7.5 on, Sort is on the CPU).
  The BPU firmware loads and links that code; bpurt hands it a copy of the code and the two tables
  it needs, byte for byte as the vendor runtime builds them. nash-m and nash-p files, nodes
  compiled for one core or for several. On the S600 every core gets a copy of its own, as from the
  vendor runtime: each core's firmware links the copy it runs for the addresses that core sees.
- **L2M**: the S600's BPU has 24 MiB of on-chip L2 memory, and graphs compiled with `max_l2m_size`
  keep some of their temporaries there (a four-core graph one space per core, each core's task
  addressing all four). bpurt takes it as the vendor runtime does — one 6 MiB partition per core from
  hb_mem's SRAM heap, mapped for every core — lays the spaces out by the vendor's rule (in the order
  the node lists them, each in the first partition with room for it, at the file's alignment), and
  builds the task descriptors byte for byte as the vendor runtime does. A process has one L2M: graphs
  that use it take turns, even on separate Scratches. The L2M belongs to the whole board: what one
  process holds, no other can have, and building a graph that cannot get it throws `bpurt::Error`.
- **File descriptions**: the configuration the vendor's LLM toolchain embeds in a language model
  (JSON, up to megabytes) — what `hbDNNGetHBMDesc` returns — is read by
  `Model::fileDescription()` without loading the file.

Anything it does not recognise is refused at load, with the reason; nothing is run on a guess.
`bpurt::Model::describe()` (`bpurt.Model.describe()` in Python, `bpurt-run info` on the command
line) lists, without loading the file, whether each graph can run.

## Benchmarks

Measured on an **RDK S100P** unless noted; libdnn → bpurt. In the first three groups (models with
much on the CPU, CPU kernels, models through BCDL) the outputs are bit-identical to libdnn.

**Models with much on the CPU**, whole model, end to end:

| Model | libdnn | bpurt |
|---|---|---|
| OSNet with InstanceNorm | 80.9 ms | **8.4 ms** |
| ResNet-18 classifier | 0.93 ms | **0.85 ms** |
| a block-quantized linear benchmark | 13.1 s | **0.92 s** |
| SigLIP variants (Sort on the SPU; LayerNorm / Linear / Cast on the CPU) | 29.6 ms · 70.9 ms | **12.3 ms · 31.1 ms** |
| SigLIP variant with f16 Linear on the CPU | 52.6 s | **3.5 s** |
| four detection models with an SPU TopK | 27.2 · 47.1 · 26.3 · 63.5 ms | 27.2 · 47.0 · 26.2 · **51.0 ms** |

**CPU kernels alone** (`bpurt_kernels_vs_stock --time`: both kernels called directly on the same
tensors, min of 3; not under the timing lock, so indicative):

| Kernel | vendor | bpurt |
|---|---|---|
| LayerNorm (OSNet) | 20.9 ms | **1.55 ms** |
| f16 Linear 1152×1152 (SigLIP) | 1525 ms | **108 ms** |
| f16 Linear 4304×1152 (SigLIP) | 5697 ms | **387 ms** |
| BlockQuantize | 9.0 ms | **0.56 ms** |
| block-quantized MatMul | 14.0 ms | **0.86 ms** |
| Sort, a row of 5000 f32 (toolchain 4.7.5) | 0.55 ms | **0.06 ms** |

**Through BCDL** (inference, median, the three runtimes alternating back to back; "libdnn" is the vendor's as shipped, which BCDL gives its own CPU kernels by default):

| Model | libdnn | libdnn + BCDL's CPU kernels | bpurt |
|---|---|---|---|
| YOLO26n detection | 1.14 ms | 1.14 ms | **0.98 ms** |
| LingBot depth refinement (int16) | 1439.6 ms | 894.4 ms | 894.4 ms |
| PointPillars voxel encoder | 285.7 ms | 21.1 ms | **14.2 ms** |
| PointPillars backbone | 105.6 ms | 14.5 ms | **13.9 ms** |
| PP-OCR recognition | 4.78 ms | 4.78 ms | **2.83 ms** |
| Silero VAD | 0.34 ms | 0.33 ms | **0.22 ms** |

**LLM (through BLLM, S100P)**: each cell is libdnn as the vendor ships it / libdnn with BLLM's CPU plugin / bpurt (median, each run its own process, the three alternating):

| Model | prefill chunk | first token (300 tokens) | BPU memory |
|---|---|---|---|
| Qwen3.5-0.8B | 282 / 172 / **155** ms | 2.83 / 1.72 / **1.55** s | 1370 / 1370 / **1256** MiB |
| Qwen3.5-2B | 306 / 195 / **179** ms | 3.05 / 1.95 / **1.79** s | 2478 / 2478 / **2362** MiB |
| Qwen3.5-4B | 698 / 403 / **375** ms | 6.98 / 4.03 / **3.75** s | 5637 / 5637 / **5325** MiB |

**S600, several cores**: one graph, one Scratch and one stream per core, 32 frames:

| Model | 1 core | 2 cores | 4 cores |
|---|---|---|---|
| yolov5x 672 | 263.8 ms | 133.1 ms | 68.8 ms |
| yolo11n 640 | 25.5 ms | 13.6 ms | 8.1 ms |

`kAnyCore`: on an S600, 8 graphs on 8 threads (yolo11n, yolov5x; 40 runs per graph) gave each core
exactly a quarter of the runs, outputs bit-identical, and the throughput of hand-placed graphs
(yolov5x on 4 cores: 473 vs 474 runs/s).

**LLM (through BLLM, S600, Qwen3.5-4B; libdnn with BLLM's CPU plugin)**:

| | libdnn | bpurt |
|---|---|---|
| a prefill chunk | 415.2 ms | **185.6 ms** (2.24x) |
| first token of a 300-token prompt | 4136 ms | **1856 ms** |
| decode | 14.31 tok/s | **14.84 tok/s** |
| BPU memory | 17711 MiB | **13476 MiB** (−24%) |
| a turn with a 970-token prompt | 20.2 s | **12.7 s** |

**Graphs with L2M (through BLLM, S600, PaddleOCR-VL-1.8's four-core build, vision tower and
decoder both using L2M)**: four layout elements, best of 3 rounds each, the two runtimes
alternated. libdnn as shipped (BLLM's CPU plugin off; these files have no CPU nodes, so the plugin
changes nothing), its L2M split `6:6:6:6` as BLLM sets it. Replies to 145 layout elements word for
word libdnn's.

| | libdnn | bpurt |
|---|---|---|
| vision tower (one image) | 98–114 ms | **94–110 ms** |
| first token | 172–253 ms | **167–247 ms** |
| decode | 162–170 tok/s | **189–199 tok/s** (+17%) |

**int8 matrix multiply** (`bpurt::ops`, every element the exact int32 sum), the whole call — copies
into and out of BPU memory included — median, against `bpurt::ops`' own CPU kernel on all six cores;
`Device::Auto` picked the faster one in every row:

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

Single tiles reach 16 TOPS (2048 × 1536 × 2048 in 0.81 ms); a whole 4096³ call, copies included,
10 TOPS. The first call that uses the BPU in a process also opens the driver, about 0.7 s, as any
model does.

Against numpy on the same board (Python, median; numpy's float32 matmul goes through its BLAS and is
exact only while every sum stays below 2^24, its int32 matmul has no BLAS):

| M × K × N | numpy int32 `@` | numpy float32 `@` | `bpurt.ops`, CPU | `bpurt.ops`, BPU |
|---|---|---|---|---|
| 512³ | 331 ms | 1.74 ms | 0.49 ms | **0.36 ms** |
| 1024³ | 4956 ms | 12.6 ms | 3.35 ms | **0.76 ms** |
| 2048³ | — | 96.6 ms | 25.0 ms | **2.34 ms** |
| 4096³ | — | 765 ms | 201 ms | **17.1 ms** |
Numbers for more models (the official LLM 2.0 packages among them) are in [BLLM](https://github.com/ruisv/bllm)'s changelog.

To reproduce on the board: `bpurt-run perf` times one model; `tests/board_test.sh`, after the
comparison, times both runtimes, each in its own process and in turn (libdnn, bpurt, bpurt,
libdnn), holding a lock file so that nothing else taking the same lock runs on the BPU meanwhile.

## Documentation

| Document | What it covers |
|---|---|
| [`docs/API.md`](docs/API.md) | **Python API reference** — every class, function, property and constant of `import bpurt`, with usage. ([简体中文](docs/API.zh.md)) |
| [`docs/CPP_API.md`](docs/CPP_API.md) | **C++ API reference** — every header under `include/bpurt/`: runtime, streams, status, timeline, OpenCV, hbDNN compatibility. ([简体中文](docs/CPP_API.zh.md)) |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | How to build on the board, test and submit changes; the acceptance line and the conventions. ([简体中文](CONTRIBUTING.zh.md)) |
| [`CHANGELOG.md`](CHANGELOG.md) | Changes (Keep a Changelog / SemVer). ([简体中文](CHANGELOG.zh.md)) |

The public headers are in [`include/bpurt/`](include/bpurt/), each opening with a comment that
states its rules; the command-line tools are in [`tools/`](tools/).

## Requirements

- An **RDK S100 / S100P / S600** board (RDK OS, aarch64), whose OS image carries libbpu: the header
  `hb_bpu.h` and `libbpu.so`, under `/usr/hobot` by default.
- Compiled `.hbm` files are specific to a BPU architecture: nash-m and nash-e run on the S100 /
  S100P, nash-p on the S600.
- To build from source: CMake ≥ 3.22, a C++17 compiler (GCC 11 on the board), Ninja (optional).
- The Python package: Python 3.9–3.14 and numpy; nanobind to build it from source.
- Optional: OpenCV 4 or 5 (`bpurt/opencv.h`).
- `bputop` needs the C++ standard library alone, no hobot library at all.

## Build from source

On the board:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
cmake --install build --prefix "$CONDA_PREFIX"   # or any prefix
```

This builds `libbpurt.so`, `bpurt-run`, `bputop`, the board tests and, when a Python with nanobind
is found, the Python package. CMake options:

| Option | Default | Effect |
|---|---|---|
| `BPURT_BPU_ROOT` | `/usr/hobot` | where `include/hb_bpu.h` and `lib/libbpu.so` are looked for |
| `BPURT_BUILD_PYTHON` | `ON` | build the Python package (needs nanobind) |
| `BPURT_BUILD_TESTS` | `ON` | build the board tests |
| `BPURT_BUILD_BPUTOP` | `ON` | build `bputop` |
| `BPURT_HBTL_INCLUDE_DIR` | empty | the vendor's CPU kernel headers (`ude/`, `hbtl/`), needed only by `bpurt_kernels_vs_stock` |

Without libbpu (off the board, say) only `bputop` is built, with a warning.

The kernel pack of `bpurt::ops` (`ops/gemm_nashm.hbm` and its manifest `.json`) is installed into
`<prefix>/share/bpurt/ops`; to run from the build tree, set `BPURT_OPS_DIR=ops`. The pack is made on
the convert host by `tools/ops/gen_gemm.py` (the same toolchain makes the same bytes) and timed on the
board by `tools/ops/time_pack.py`, which writes each tile's time into the manifest; see
[`CONTRIBUTING.md`](CONTRIBUTING.md).

Other projects use `find_package(bpurt)` and link `bpurt::bpurt`, or pkg-config `bpurt`. The CMake
package is compatible within a minor version: a program built for 0.3 takes a 0.3.x library.

## Tests

All on the board. The acceptance line: byte for byte what the vendor runtime, libdnn, gives.

| Program | What it checks |
|---|---|
| `bpurt_compare` | every output against libdnn, byte for byte; timing, soak and failure paths (`tests/compare.cc`) |
| `tests/board_test.sh` | the above over a set of models |
| `bpurt_stream_test` | streams and events give what plain runs give; ordering, cross-stream waits, failure propagation |
| `bpurt_anycore_test` | `kAnyCore` graphs run from several threads at once, every output bit-identical to a core-0 reference; on a board with several cores every core is used |
| `bpurt_turn_test` | two graphs compiled for several cores run from two threads at once, at one priority and at two; every output bit-identical to a reference, no timeout |
| `bpurt_reset_test` | a run made to fail with a timeout; after `reset()` the outputs are bit-identical to before and memory is unchanged |
| `bpurt_opencv_test` | `cv::Mat` in BPU memory: allocation, ROIs, pixels written in place by OpenCV and bound to a graph, bit-identical to copied pixels |
| `bpurt_kernels_vs_stock` | the CPU kernels against the vendor's, called directly (needs the vendor's CPU kernel headers) |
| `bpurt_ops_test` | `bpurt::ops`'s int8 matrix multiply: both devices against an int64 reference, element for element (random values, ±128 extremes, sizes off the tile grid, misaligned rows, K cut into chunks, int32 wrap-around), plus timing and a sweep for the CPU / BPU crossover |
| `bpurt_desc_dump` | writes the task descriptors built for a graph without running it, or compares them byte for byte with ones another runtime built |
| `tests/test_python.py` | the Python package; with `BPURT_REF_PYTHON` (a Python that has the vendor's `hbm_runtime`), every output element against libdnn |

```bash
tests/board_test.sh "model.hbm:graph" "llm.hbm:prefill,decode"
./build/bpurt_stream_test model.hbm
BPURT_TEST_MODELS="a.hbm b.hbm" PYTHONPATH=build/python pytest -q tests/test_python.py
```

How to run each, and their environment variables, is in [`CONTRIBUTING.md`](CONTRIBUTING.md#tests).

## Contributing

Issues and pull requests are welcome. The full guide is [`CONTRIBUTING.md`](CONTRIBUTING.md); in
short:

- **Edit anywhere, build and test on the board.** libbpu exists only on RDK boards.
- **Bit-identical is the acceptance line.** After a change to the runtime or a CPU kernel,
  `bpurt_compare` / `tests/board_test.sh` must still match libdnn byte for byte; CPU kernels must
  also pass `bpurt_kernels_vs_stock`.
- **Refuse what is not understood.** Accept only what has been checked against the vendor runtime;
  refuse everything else at load, with the reason.
- **Commit messages** say what changed, why, and how it was checked on which board; user-visible
  changes also go into [`CHANGELOG.md`](CHANGELOG.md) and [`CHANGELOG.zh.md`](CHANGELOG.zh.md).

## Related projects

- [**BCDL**](https://github.com/ruisv/bcdl) — vision and speech on the RDK BPU; runs its models on
  bpurt by default.
- [**BLLM**](https://github.com/ruisv/bllm) — LLMs and VLMs on the RDK BPU; runs its models on
  bpurt by default.

## Acknowledgements

- **D-Robotics** — the RDK S100 / S100P / S600 platform, the libbpu driver library, the OpenExplorer
  toolchain, and the official runtime that serves as the reference.
- **[nanobind](https://github.com/wjakob/nanobind)** — the Python binding layer.
- **[OpenCV](https://opencv.org/)** — the image library `bpurt/opencv.h` works with.
- **[Perfetto](https://perfetto.dev/)** — for viewing timelines.

## License

bpurt is licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE).
