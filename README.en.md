# bpurt

[中文](README.md)

bpurt runs compiled BPU models (`.hbm`) on D-Robotics RDK S100 / S100P / S600 boards. It goes through the public headers of libbpu, the board's user-space driver library, alone: no libdnn, libhbrt4 or libhbtl.

- **Parses model files itself**: graphs, tensors, nodes, memory spaces and relocations. A file is copied into BPU memory once, and its graphs share the weights.
- **Builds task descriptors itself**: each BPU node is one libbpu task whose descriptor is built at load time and then only resubmitted.
- **Runs CPU nodes itself**: the CPU nodes between BPU segments run on bpurt's own NEON kernels, bit-identical to the vendor's.
- **Coexists with libdnn**: both keep working in the same process.
- **Streams and events**: queue BPU and CPU work asynchronously, in the manner of CUDA streams.
- **bputop**: a BPU monitor in the manner of nvtop, reading only /proc and sysfs.
- **bpurt-run**: describe a model and time it, in the manner of the vendor's hrt_model_exec.
- **Timeline**: `BPURT_TRACE=file.json` records graph runs, BPU nodes and CPU nodes for Perfetto.

## What it runs

| Board | Files | Notes |
|---|---|---|
| S100P, S100 (1 BPU core) | nash-m, nash-e | |
| S600 (4 BPU cores) | nash-p | including graphs compiled for several cores |

- **CPU operators**:
  - MatMul (f32), Linear (f32, f16), LayerNorm and LayerNormNoAffine (f32, f16, over any axes);
  - quantize / dequantize, the per-row dynamic BlockQuantize and the int8 BlockQuantizedTransRhsMatmul;
  - Cast, ReduceSum, Softmax, Resize2dBilinearNHWC, Greater, ScatterND, GatherND, and nodes that only re-view bytes.

  Every kernel gives the vendor's own kernel's results bit for bit. The vendor's LayerNorm, Linear and block-quantized MatMul are scalar reference code; bpurt's vectorised ones are 6–16x faster on an S100P (a whole model: an OSNet with InstanceNorm, 81 -> 8.4 ms).
  - f32 MatMul has two algorithms, chosen with `GraphOptions::matmul`: `Stock` (the default) is bit-identical to the vendor's kernel; `Fused` uses fused multiply-adds, is faster, and is what BLLM's CPU plugin for the vendor runtime computes.
- **Image inputs**: the luma and chroma planes of NV12, with row strides given at run time. Files for the S100 / S100P need 32-byte alignment, files for the S600 need 64.
- **Quantised tensors**: the s16 inputs, caches and logits from the vendor's LLM toolchain, with the scales libdnn gives.
- **SPU calls**: BPU nodes that call code on the SPU, the RISC-V core inside the BPU (where the compiler puts TopK and Sort). The BPU firmware loads and links that code; bpurt hands it a copy of the code and the two tables it needs, byte for byte as the vendor runtime builds them. nash-m files so far.

Anything it does not recognise is refused at load, with the reason; nothing is run on a guess. `bpurt::Model::describe()` lists, without loading the file, whether each graph can run. To test how a program copes with a file bpurt cannot run (falling back to the vendor runtime, say), set `BPURT_REFUSE=a.hbm:b.hbm`: the files listed are refused.

## Build (on the board)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
cmake --install build --prefix "$CONDA_PREFIX"   # or any prefix
```

Other projects use `find_package(bpurt)` and link `bpurt::bpurt`, or pkg-config `bpurt`. libbpu is looked for under `/usr/hobot`; change it with `-DBPURT_BPU_ROOT`.

bpurt is a shared library, and has to be: a process must hold one copy of it, which owns the BPU core handle, the record of all BPU memory and the turn-taking between multi-core graphs.

## Use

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

When a run fails on the BPU (say it exceeds `GraphOptions::timeout_ms` or `RunOptions::timeout_ms`), the graph is marked `broken()` and refuses to run; `g.reset()` frees the cancelled BPU tasks and the graph runs again, with no need to build it anew.

Inputs and outputs live in `bpurt::Buffer`s. `Buffer::create()` allocates through libbpu. `Buffer::wrap()` uses memory from the vendor's hb_mem allocators without copying it: UCP, a decoder's or the camera's frames. One Buffer can be bound to an output of one graph and an input of another, which is how an LLM's decode and prefill pass their caches back and forth.

### Python

```python
import bpurt, numpy as np

m = bpurt.Model.open("yolo.hbm")
g = bpurt.Graph(m)                 # the file's first graph, or Graph(m, "name")
outs = g(image)                    # copy inputs in, run, copy outputs out

np.copyto(g.input(0), image)       # or write the input view directly (no copy)
g.run()                            # cleans inputs first, invalidates outputs after
boxes = g.output(0)                # and read the output view
```

- `g.input(i)` / `g.output(i)` are numpy views straight onto BPU memory, laid out with the tensor's own strides.
- `bpurt.empty(shape, dtype)` makes a numpy array in BPU memory, `bpurt.empty_for(g.inputs[i])` one laid out as a given tensor (row padding included). numpy and OpenCV (`cv2.resize(src, size, dst=a)`) write it in place, and `g.bind_input(i, a)` hands it to the graph without a copy; for image inputs whose strides are given at run time, they are taken from the array.
- `bpurt.Stream`, `bpurt.Event`, `bpurt.bpu_memory()` and `bpurt.trace_start()` match their C++ counterparts.
- Calls that wait for the BPU release the GIL.

The package is built whenever a Python with nanobind is found:
- use it from the build tree with `PYTHONPATH=build/python`;
- once installed it is in `<prefix>/lib/pythonX.Y/site-packages/bpurt`.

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

- Work on one stream runs in order. Different streams run concurrently; events order and time work across them.
- Failures are sticky: later work is skipped, events recorded are marked failed, and `synchronize()` throws once, after which the stream is usable again.
- The rules are in `include/bpurt/stream.h`.

### Sharing memory with OpenCV

BPU memory is ordinary memory the CPU maps, so a `cv::Mat` can live in it: OpenCV writes the pixels in place and the graph reads the same bytes, with no copy in between (`include/bpurt/opencv.h`, header-only; bpurt itself does not link OpenCV).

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

- `bpurt::cv::allocator()` is a `cv::MatAllocator` whose Mats all live in BPU memory; after `cv::Mat::setDefaultAllocator(bpurt::cv::allocator())`, so do the Mats OpenCV makes (e.g. `cv::resize`'s output).
- `bpurt::cv::bufferOf(m)` finds the Buffer and offset of a Mat (ROIs included); underneath is `Buffer::containing(p)`, which finds the Buffer of any CPU address inside one.
- The one thing to mind is the CPU cache: `clean` after the CPU wrote and before the BPU reads, `invalidate` after the BPU wrote and before the CPU reads (`run()` does both for the tensors bound to the graph, as `RunOptions` says).

### Several cores (S600)

Graphs compiled for several cores take cores 0..n-1 by themselves. A graph compiled for one core runs on the core `GraphOptions::core` names (`Graph(m, core=2)` in Python).

To use all four cores, make one Graph per core, each with its own Scratch and stream, as with several GPUs under CUDA. Measured on an S600, 32 frames:

| Model | 1 core | 2 cores | 4 cores |
|---|---|---|---|
| yolov5x 672 | 263.8 ms | 133.1 ms | 68.8 ms |
| yolo11n 640 | 25.5 ms | 13.6 ms | 8.1 ms |

On cores 1–3, the task descriptors are byte-identical to the ones the vendor runtime builds for the same core.

The core can also be left open: with `GraphOptions::core = bpurt::kAnyCore` (in Python `core=bpurt.ANY_CORE`) a graph keeps tasks for every core, and each run goes to the core with the least work of this process in flight; `lastRun().core` says which. Several such graphs, each with its own Scratch, run from threads or streams spread themselves over the cores. On an S600, 8 graphs on 8 threads gave each core exactly a quarter of the runs, outputs bit-identical, and the throughput of hand-placed graphs (yolov5x on 4 cores: 473 vs 474 runs/s). `bpurt-run perf --cores 4 --any` measures it.

### Timeline (profiler)

```bash
BPURT_TRACE=trace.json ./my_app     # written when the process exits
```

Open it in Perfetto (ui.perfetto.dev) or chrome://tracing to see:
- every graph run;
- every BPU node, on a track per core;
- every run of CPU nodes, named by its operators;
- stream host functions and waits.

In code, `bpurt::traceStart(path)` / `traceStop()` record just a part.

### Command line: bpurt-run

```bash
bpurt-run info model.hbm               # each graph's inputs, outputs, CPU operators, whether it runs here (no load)
bpurt-run perf model.hbm --iters 200   # random inputs: latency (min/median) and throughput
bpurt-run perf model.hbm --cores 4     # S600: one copy of the graph and one stream per core
```

### Memory and load

`bpurt::bpuMemory()` and `bpurt::bpuStatus()` read /proc and sysfs and allocate nothing. `bputop` is built on them:

```bash
bputop            # interactive: q quits, s changes the sort, +/- the interval
bputop --once     # print once
bputop --json     # machine-readable
```

## Tests (on the board)

| Program | What it checks |
|---|---|
| `bpurt_compare` | every output against libdnn, byte for byte; timing, soak and failure paths (`tests/compare.cc`) |
| `tests/board_test.sh` | the above over a set of models |
| `bpurt_stream_test` | streams and events give what plain runs give; ordering, cross-stream waits, failure propagation |
| `bpurt_kernels_vs_stock` | the CPU kernels against the vendor's, called directly (needs the vendor's kernel headers) |
| `bpurt_desc_dump` | writes the task descriptors built for a graph, without running it |
| `bpurt_reset_test` | a run made to fail with a timeout; after `reset()` the outputs are bit-identical to before and memory is unchanged |
| `bpurt_opencv_test` | `cv::Mat` in BPU memory: allocation, ROIs, pixels written in place by OpenCV and bound to a graph, bit-identical to copied pixels |
| `tests/test_python.py` | the Python package; with `BPURT_REF_PYTHON` (a Python that has the vendor's `hbm_runtime`), every output element against libdnn |

## License

Apache-2.0
