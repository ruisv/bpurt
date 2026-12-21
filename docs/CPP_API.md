# bpurt C++ API reference

**English** | [简体中文](CPP_API.zh.md)

Complete reference for the C++ library (namespace `bpurt`). The public headers under
[`include/bpurt/`](../include/bpurt/) are the source of truth — each opens with a comment stating its
rules; this document summarizes them with usage. For the Python package see [`API.md`](API.md); the
names map 1:1 (C++ camelCase ⇄ Python snake_case).

- [Linking](#linking) · [Conventions](#conventions) · [Worked example](#worked-example)
- `runtime.h`: [Version](#version) · [Errors and element types](#errors-and-element-types) ·
  [TensorInfo](#tensorinfo) · [GraphInfo](#graphinfo) · [Buffer](#buffer) ·
  [Scratch](#scratch) · [Model](#model) · [Graph options](#graph-options) · [Graph](#graph) ·
  [Image inputs](#image-inputs) · [Process-wide functions](#process-wide-functions)
- `stream.h`: [Streams and events](#streams-and-events) · [Device](#device)
- `status.h`: [BPU memory and load](#bpu-memory-and-load)
- `trace.h`: [Timeline](#timeline)
- `opencv.h`: [OpenCV](#opencv)
- `ops.h`: [Matrix multiply on the BPU](#matrix-multiply-on-the-bpu-opsh)
- `dnn_compat.h`: [hbDNN tensor properties](#hbdnn-tensor-properties)
- [Environment variables](#environment-variables) · [Command-line tools](#command-line-tools)

## Linking

The umbrella header pulls in `runtime.h`, `stream.h`, `status.h` and `trace.h`:

```cpp
#include <bpurt/bpurt.h>
```

`opencv.h` and `dnn_compat.h` are header-only extras you include yourself. With CMake,
`find_package(bpurt)` provides the `bpurt::bpurt` target (headers, the library and its thread
dependency):

```cmake
find_package(bpurt 0.3 CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE bpurt::bpurt)
```

Or with pkg-config: `pkg-config --cflags --libs bpurt`. The CMake package is compatible within a
minor version (0.3 takes 0.3.x), and the library's soname carries major and minor
(`libbpurt.so.0.3`): a program built against 0.2 must be rebuilt for 0.3.

libbpurt links libbpu privately; nothing in `runtime.h`, `stream.h`, `status.h` or `trace.h` includes
a vendor header, so a program building against bpurt needs no hobot headers. bpurt is a shared library
on purpose: a process must hold **one** copy, which owns the BPU core handle, the record of every BPU
allocation (released at exit) and the turn-taking between multi-core graphs. Do not link it
statically into two libraries of one process.

Everything that touches the BPU runs only on an RDK S100 / S100P / S600 board. `status.h` alone
needs no BPU and no hobot library.

## Conventions

- **Namespace** `bpurt`; the OpenCV helpers in `bpurt::cv`. `bpurt::detail` is internal.
- **Errors** — every failure throws `bpurt::Error` (a `std::runtime_error`) with a message that says
  why. There are no return codes.
- **Ownership** — `Model`, `Buffer` and `Scratch` are made by static factories and held by
  `std::shared_ptr`; `Graph` and `Stream` are ordinary non-copyable objects. A `Graph` keeps its
  `Model` alive; a binding keeps its `Buffer` alive.
- **Threads** — a `Graph` is not thread-safe: use it from one thread at a time. Other graphs may run
  on other threads meanwhile; graphs sharing a `Scratch` take turns, and so do graphs that use the
  S600's on-chip L2 memory (files compiled with `max_l2m_size`), whatever their `Scratch`.
- **CPU caches** — BPU memory is cached by the CPU, and caches are not kept coherent for you. After
  the CPU wrote and before the BPU reads, *clean* (`Buffer::clean`, or
  `RunOptions::clean_inputs`); after the BPU wrote and before the CPU reads, *invalidate*
  (`run()` does that for the outputs unless asked not to).
- **No guessing** — anything bpurt does not recognise in a file is refused at load, with the
  reason (`GraphInfo::unsupported`); nothing is run on a guess, and nothing falls back to the
  vendor's kernels.

## Worked example

```cpp
#include <bpurt/bpurt.h>

#include <cstdio>
#include <cstring>

int main() try {
  // Does it run here? (nothing is loaded into BPU memory)
  for (const bpurt::GraphInfo& gi : bpurt::Model::describe("model.hbm"))
    std::printf("%s: %s\n", gi.name.c_str(), gi.unsupported.empty() ? "runs here" : gi.unsupported[0].c_str());

  auto model = bpurt::Model::open("model.hbm");
  bpurt::Graph g(model, model->graphNames()[0]);

  std::memcpy(g.inputData(0), data, g.input(0).byte_size);   // the graph's own input buffer
  bpurt::RunOptions o;
  o.clean_inputs = true;                                     // the CPU wrote the input
  g.run(o);                                                  // outputs are invalidated
  const float* out = static_cast<const float*>(g.outputData(0));
  std::printf("%.3f ms (BPU %.3f, CPU %.3f)\n", g.lastRun().total_ms, g.lastRun().bpu_ms, g.lastRun().cpu_ms);

  g.submit(o);         // or asynchronously: the first BPU segment is queued ...
  prepareNextFrame();  // ... while the CPU does something else
  g.wait();            // the rest of the run; outputs invalidated
} catch (const bpurt::Error& e) {
  std::fprintf(stderr, "bpurt: %s\n", e.what());
  return 1;
}
```

---

## Version

`bpurt/runtime.h`, `bpurt/version.h` (generated by CMake)

```cpp
const char* version();   // the loaded library's version, "major.minor.patch"

#define BPURT_VERSION        "0.3.1"   // the version a program is compiled against
#define BPURT_VERSION_MAJOR  0
#define BPURT_VERSION_MINOR  3
#define BPURT_VERSION_PATCH  1
```

`version()` is the library loaded at run time, which may be newer than the `BPURT_VERSION` the
program was compiled against.

## Errors and element types

`bpurt/runtime.h`

```cpp
class Error : public std::runtime_error { using std::runtime_error::runtime_error; };

enum class DType : uint8_t { Unknown, S4x2, S8, U8, Bool, S16, U16, F16, S32, U32, F32, S64, U64, F64 };
size_t dtypeSize(DType t);       // bytes per element (S4x2: one byte holds two); 0 for Unknown
const char* dtypeName(DType t);  // "s4x2", "s8", "u8", "bool", "s16", "u16", "f16", "s32", "u32",
                                 // "f32", "s64", "u64", "f64"; "unknown"
```

## TensorInfo

`bpurt/runtime.h` — one input or output of a graph.

| Field | Type | Meaning |
|---|---|---|
| `name` | `std::string` | the tensor's name |
| `dtype` | `DType` | element type |
| `dims` | `std::vector<int64_t>` | shape |
| `strides` | `std::vector<int64_t>` | bytes from one index to the next, per dimension; `-1` where the caller gives the stride at run time (the row and batch strides of an image plane, see [Image inputs](#image-inputs)) |
| `byte_size` | `uint64_t` | the tensor's size as its type gives it: first element to the end of the last, rounded up (to 256 bytes in the files seen), never past its memory space |
| `buffer_size` | `uint64_t` | bytes a buffer bound to this tensor must hold (strides given at run time: at the tightest allowed) |
| `offset` | `uint64_t` | where the tensor starts inside that buffer |
| `alignment` | `uint64_t` | the boundary the bound memory (buffer + binding offset) must start on, as the file asks; strides given at run time are multiples of it too |
| `scales` | `std::vector<float>` | quantisation: `real = scale * (stored - zero_point)` |
| `zero_points` | `std::vector<int32_t>` | |
| `quant_axis` | `int` | with several scales, the axis they run along; `-1` with one |

`scales` is empty when the values are stored as they are (every `hb_compile` model). LLM graphs from
the vendor's LLM toolchain carry one scale per tensor (zero point 0) on their s16 inputs, caches and
logits, as libdnn describes them. A tensor whose quantisation bpurt cannot decode is refused, not
described wrongly.

## GraphInfo

`bpurt/runtime.h` — a graph, and whether bpurt can run it here.

| Field | Type | Meaning |
|---|---|---|
| `name` | `std::string` | |
| `inputs`, `outputs` | `std::vector<TensorInfo>` | in order |
| `bpu_nodes`, `cpu_nodes` | `size_t` | nodes run on the BPU, on the CPU |
| `bpu_tasks` | `size_t` | libbpu tasks (a node compiled for several cores has one per core) |
| `cores` | `size_t` | BPU cores the graph was compiled for |
| `temporary_bytes` | `uint64_t` | node-private scratch (shared between nodes) |
| `intermediate_bytes` | `uint64_t` | tensors passed between BPU and CPU nodes |
| `cpu_ops` | `std::vector<std::string>` | the distinct CPU operators, e.g. `"native::MatMul"` |
| `unsupported` | `std::vector<std::string>` | why bpurt cannot run it here; empty: it can |
| `description` | `std::string` | JSON the toolchain embedded, often empty |

## Buffer

`bpurt/runtime.h` — BPU memory, mapped for the device. Zero-filled and cache-clean when created.
Not copyable; held by `std::shared_ptr`.

```cpp
static std::shared_ptr<Buffer> create(uint64_t size);
static std::shared_ptr<Buffer> wrap(ExternalMemory memory);
static std::shared_ptr<Buffer> containing(const void* p, uint64_t* offset = nullptr);

void* data() const;
uint64_t size() const;
void clean(uint64_t offset = 0, uint64_t length = UINT64_MAX) const;       // CPU wrote, BPU reads next
void invalidate(uint64_t offset = 0, uint64_t length = UINT64_MAX) const;  // BPU wrote, CPU reads next
uint64_t deviceAddress() const;   // the BPU's view of data(), for diagnostics
```

- **`create(size)`** allocates through libbpu.
- **`wrap(memory)`** uses memory another allocator owns without copying it: anything from the
  vendor's hb_mem allocators — UCP's `hbUCPMalloc*`, a hardware decoder's or the camera's frames. It
  is mapped for the BPU for the Buffer's lifetime, by its CPU address, the way the vendor runtime maps
  such memory; the CPU reads and writes it through the owner's address. The owner keeps the memory
  alive until `release` runs (or the Buffer is destroyed). Several Buffers may wrap parts of one
  allocation (the luma and chroma planes of a frame). Memory the driver does not know (plain
  `malloc`) is refused: throws `Error` if the driver cannot map it.
- **`containing(p, &offset)`** — the live Buffer of this process (made by `create()` or `wrap()`)
  whose memory holds CPU address `p`, and `p`'s offset in it; `nullptr` when none does. Memory handed
  around as a plain pointer — a numpy array, a `cv::Mat` — can be bound to a graph this way.

A Buffer cannot be handed to libdnn.

```cpp
struct ExternalMemory {
  void* data = nullptr;   // the owner's CPU address of the first byte
  uint64_t size = 0;
  // Optional cache maintenance for a byte range from `data`; without them the driver library's
  // own is used, which works on mapped hb_mem memory. Give the owner's (e.g. hbUCPMemFlush) where
  // it keeps its own books.
  std::function<void(uint64_t offset, uint64_t length)> clean, invalidate;
  std::function<void()> release;   // once the Buffer is gone and the BPU no longer refers to it
};
```

```cpp
// Memory from UCP, used by a graph without a copy (as tests/compare.cc does with --wrap).
auto* m = new hbUCPSysMem{};
hbUCPMallocCached(m, size, 0);
bpurt::ExternalMemory e;
e.data = m->virAddr;
e.size = size;
// hbUCPMemFlush works on the whole allocation; the range is a hint it may ignore.
e.clean = [m](uint64_t, uint64_t) { hbUCPMemFlush(m, HB_SYS_MEM_CACHE_CLEAN); };
e.invalidate = [m](uint64_t, uint64_t) { hbUCPMemFlush(m, HB_SYS_MEM_CACHE_INVALIDATE); };
e.release = [m]() {
  hbUCPFree(m);
  delete m;
};
g.bindInput(0, bpurt::Buffer::wrap(std::move(e)));
```

## Scratch

`bpurt/runtime.h` — memory for the intermediate and temporary data of graphs that never run at the
same time.

```cpp
static std::shared_ptr<Scratch> create();
uint64_t size() const;   // bytes allocated so far (0 before the first run)
```

A model's graphs share one by default (`Model::scratch()`); pass the same Scratch to graphs of
different models to share across them. It grows to the largest graph attached to it; graphs using
one Scratch take turns (`run()` holds its lock). Give graphs a Scratch each to run them at the same
time.

## Model

`bpurt/runtime.h` — one `.hbm` file: parsed, copied into BPU memory and relocated.

```cpp
struct LoadOptions {
  uint64_t one_block_max = 1ull << 30;
};

static std::shared_ptr<Model> open(const std::string& path, const LoadOptions& options = {});
static std::vector<GraphInfo> describe(const std::string& path);
static std::string fileDescription(const std::string& path);

std::string description() const;
const std::string& path() const;
const std::string& march() const;      // "nash-m", "nash-e", "nash-p"
const std::string& toolkit() const;    // the compiler version that produced the file
std::vector<std::string> graphNames() const;
GraphInfo info(const std::string& graph) const;
std::shared_ptr<Scratch> scratch() const;
uint64_t imageBytes() const;                 // BPU memory holding the file
std::vector<uint64_t> imageBlocks() const;   // the blocks of it, in bytes
```

- **`open()`** — a file is loaded once per process: `open()` on a path already open (compared by
  real path) returns the same `Model` and ignores `options`. A file that needs at most
  `one_block_max` bytes of BPU memory is loaded as one block; a larger one as two, its constants and
  the rest, so that no block is much more than the constants (the host-side address range a block
  takes is rounded up to a power of two). `0`: always one block. The constants cannot be split
  further — the BPU addresses all of them from one base — so a model loads only if a block that large
  is free. The graphs of one file share the weights. A file whose graphs cannot all run here still
  opens; `Graph` refuses them.
- **`describe()`** — every graph of a file without loading it into BPU memory, including whether it
  runs on this board.
- **`fileDescription()`** — the file's own description, the one the vendor runtime's
  `hbDNNGetHBMDesc` returns: the configuration the vendor's LLM toolchain embeds in a language model
  (JSON, megabytes), `""` for a file that carries none (every `hb_compile` model). Read without
  loading the file. `description()` is the same for an open model.
- **`info(graph)`** — throws `Error` for a name the file does not have.

## Graph options

`bpurt/runtime.h`

```cpp
enum class MatMulKernel {
  Stock,   // bit for bit what the vendor runtime's own kernel computes (the default)
  Fused,   // fused multiply-adds, blocked: faster, not bit-identical; what BLLM's CPU plugin computes
};

constexpr uint32_t kAnyCore = 0xffffffffu;

struct GraphOptions {
  std::shared_ptr<Scratch> scratch;   // nullptr: the model's own
  int cpu_threads = 0;
  uint32_t priority = 0;
  uint32_t core = 0;
  int timeout_ms = 60000;             // per BPU segment
  MatMulKernel matmul = MatMulKernel::Stock;
};

struct RunOptions {
  bool clean_inputs = false;
  bool invalidate_outputs = true;
  std::vector<size_t> invalidate;     // with invalidate_outputs: only these outputs; empty: all
  int timeout_ms = 0;                 // per BPU segment, this run; 0: GraphOptions::timeout_ms
};

struct RunStats {
  double total_ms = 0, bpu_ms = 0, cpu_ms = 0;
  size_t bpu_segments = 0, cpu_regions = 0;
  uint32_t core = 0;                  // where the graph's one-core BPU nodes ran
};
```

- **`cpu_threads`** — threads for CPU nodes, the caller included (at most 16). `0`:
  `BPURT_CPU_THREADS` if set, else by core count (1 below 3 cores, 2 below 12, else 4).
- **`priority`** — the libbpu task priority, see `Graph::setPriority()`.
- **`core`** — the BPU core a graph compiled for one core runs on, on a board with several (the S600:
  0..3); 0 elsewhere. To use several cores at once, make one Graph per core, each with its own
  Scratch, and run them from separate threads or streams. Graphs compiled for several cores always
  run on cores 0..n-1. **`kAnyCore`**: each run goes to the core with the fewest runs of this process
  queued on it (ties taken in turn; the graph holds its tasks for every core); several such graphs,
  each with its own Scratch, run from threads or streams spread themselves over the cores. On a board
  with one core, the same as 0.
- **`matmul`** — how f32 `native::MatMul` CPU nodes are computed. `Stock`: each output a sum, in order
  of k, of rounded products, vectorised across outputs so the order stays the vendor's. `Fused`: fused
  multiply-adds, blocked — faster and no less accurate, but not bit-identical to the vendor's kernel;
  it is what BLLM's CPU plugin for the vendor runtime computes, so a graph run this way matches the
  vendor runtime with that plugin loaded.
- **`clean_inputs`** writes the CPU caches of every input back before the run (its whole bound range).
  Leave it off when the producer already cleaned them, or when the BPU wrote them.
- **`invalidate`** — outputs the CPU never reads (caches passed from one graph to the next) need no
  invalidation.

## Graph

`bpurt/runtime.h` — one graph of a model, ready to run. Its task descriptors are built in the
constructor; the libbpu tasks are configured at `prepare()` or the first `run()`. Not copyable, not
thread-safe.

```cpp
Graph(std::shared_ptr<Model> model, const std::string& name, GraphOptions options = {});
```

Throws `Error` listing the reasons when `info().unsupported` is not empty, and for a `core` the board
does not have.

**Tensors**

```cpp
const GraphInfo& info() const;
size_t numInputs() const;
size_t numOutputs() const;
const TensorInfo& input(size_t i) const;     // Error for an index out of range
const TensorInfo& output(size_t i) const;
int inputIndex(const std::string& name) const;    // -1 when absent
int outputIndex(const std::string& name) const;
```

**Memory**

```cpp
std::shared_ptr<Buffer> inputBuffer(size_t i);
std::shared_ptr<Buffer> outputBuffer(size_t i);
void* inputData(size_t i);    // buffer + binding offset + tensor offset
void* outputData(size_t i);
void bindInput(size_t i, std::shared_ptr<Buffer> buffer, uint64_t offset = 0);
void bindOutput(size_t i, std::shared_ptr<Buffer> buffer, uint64_t offset = 0);
```

Until a buffer is bound to a tensor, the graph allocates its own on the first call to these or to
`run()`. `bindInput` / `bindOutput` bind `buffer` from `offset` on; it must hold at least
`TensorInfo::buffer_size` bytes from there, and buffer + offset must lie on
`TensorInfo::alignment` (`Error` otherwise). The binding takes effect at the next `run()`, which only
rewrites the affected task descriptors. Outputs must not overlap any other binding of the graph
(checked at that run); inputs may share memory. One Buffer can be bound to an output of one graph and
an input of another — how an LLM's decode and prefill pass their caches back and forth.

**Running**

```cpp
void prepare();                              // configure the libbpu tasks now
void run(const RunOptions& options = {});   // submit() then wait()
void submit(const RunOptions& options = {});
void wait();
bool pending() const;                        // submitted and not yet waited for
const RunStats& lastRun() const;
```

`run()` runs the graph once and returns when it is done; inputs must have been cleaned (or
`clean_inputs` set). `submit()` starts a run and returns: the graph's first BPU segment is queued, and
`wait()` does the rest — any CPU nodes and further BPU segments — then invalidates the outputs. A graph
that is one BPU segment (most vision models) runs entirely while the caller does other work. Until
`wait()` returns, the graph's buffers belong to the BPU and other graphs on the same Scratch wait their
turn. `wait()` may be called from another thread than `submit()`, but not concurrently with any other
call on this Graph.

Throws `Error` when a BPU segment fails or exceeds its timeout, for `submit()` twice without `wait()`,
`wait()` without `submit()`, `prepare()` while a run is pending, and where a CPU node's data asks for
something the vendor's kernel would do out of bounds (an index out of range).

**After a failed run**

```cpp
void reset();
bool broken() const;
```

A run that failed on the BPU (a timeout, a task the BPU did not finish) cancels its tasks; until
`reset()`, the graph refuses to run (`broken()` is true). `reset()` frees the cancelled tasks, and the
next run builds new ones from the same descriptors. Buffers and bindings stay; outputs hold whatever
the failed run left. Not while a run is in flight.

```cpp
bpurt::RunOptions o;
o.timeout_ms = 50;
try {
  g.run(o);
} catch (const bpurt::Error&) {
  if (g.broken()) g.reset();   // no need to build the graph again
}
```

**Priority**

```cpp
void setPriority(uint32_t priority);
uint32_t priority() const;
```

The libbpu task priority, applied from the next `run()`: 0 is the lowest, larger values are taken from
the queue first. The driver keeps 8 levels and the hardware 3, so values above 2 do not overtake 2
inside the BPU. Nodes compiled for several cores, of graphs on different Scratches, may be on the BPU
together when they run at one priority; one at another priority waits until this process has none in
flight, and never overtakes them (two overlapping at different priorities could wait for each other
forever).

## Image inputs

`bpurt/runtime.h`

```cpp
void setInputStrides(size_t i, const std::vector<int64_t>& strides);
std::vector<int64_t> inputStrides(size_t i) const;
```

A graph compiled for NV12 takes the luma plane `[1, H, W, 1]` and the chroma plane `[1, H/2, W/2, 2]`
(`u8`) as two inputs whose row and batch strides are left to the caller (`-1` in
`TensorInfo::strides`), so that a frame can be used where a decoder or camera put it: both planes in
one Buffer (bind the chroma input at the luma plane's size), rows padded to the producer's pitch.

Give all strides, outermost first, e.g. `{pitch * H, pitch, 1, 1}` and
`{uv_pitch * H / 2, uv_pitch, 2, 1}`. The rules, as the vendor runtime has them:

- each stride given is a multiple of `TensorInfo::alignment` (32 bytes in files for the S100 /
  S100P, 64 for the S600);
- a row stride is at least the bytes of a row, and at most 4 MiB (the largest tried);
- the batch stride is at least rows × row stride (stricter than the vendor runtime, which accepts
  less than the planes span);
- the bound memory then holds batch stride × batch bytes from such a boundary.

Until set, an input uses the tightest strides (row bytes rounded up to the alignment). Throws `Error`
for strides that break a rule. Takes effect at the next `run()`, which rewrites only the plane's size
and stride register in the task descriptors and checks that the bound buffer is large enough (one the
graph allocated itself is sized for the strides set before it was made). Inputs with fixed strides
accept exactly those. The padding is never read: outputs are the same for every stride when the
pixels are. `inputStrides(i)` returns the strides input `i` runs with.

```cpp
// A decoder's NV12 frame, both planes in one allocation, rows padded to `pitch`.
auto frame = bpurt::Buffer::wrap(ext);                     // see Buffer::wrap
g.setInputStrides(0, {pitch * H, pitch, 1, 1});
g.setInputStrides(1, {pitch * H / 2, pitch, 2, 1});
g.bindInput(0, frame, 0);
g.bindInput(1, frame, pitch * H);                          // chroma right after luma
g.run();                                                   // the decoder's writes are in memory already
```

## Process-wide functions

`bpurt/runtime.h`

```cpp
uint32_t priorityFromUcp(int ucp_priority);   // libbpu priority for a hobot UCP priority (0..255)
uint64_t allocatedBytes();                    // BPU memory bpurt holds now
void shutdown();
```

- **`priorityFromUcp`** maps as libdnn does: 255 → 2, 254 → 1, anything below → 0.
- **`allocatedBytes`** counts models, buffers, scratch and descriptors.
- **`shutdown`** releases every libbpu resource bpurt holds — tasks, memory, the core handle. It runs
  by itself at process exit (`std::atexit`), so the driver never has to clean up after bpurt; objects
  still alive afterwards must not be used. A process killed by a signal skips `atexit` and leaves the
  release to the driver, which handles it. On an RDK S100P, processes were killed with `SIGKILL` or
  `SIGTERM` in the middle of a task with an SPU call, 38 times, under bpurt and libdnn alike. None
  left BPU memory, power state or a slowdown behind, and the next process ran correctly. Turning the
  signal into a normal exit is still the tidier habit (e.g. a `SIGTERM` handler that sets a flag the
  main loop checks).

---

## Streams and events

`bpurt/stream.h` — ordered, asynchronous work for the BPU and the CPU, in the manner of CUDA streams.

A `Stream` is a queue the host fills and a thread of the stream's own empties, in order: graph
launches, CPU functions, event records and waits. The host returns from each call at once, so it can
prepare the next frame while the BPU runs this one. Work on different streams runs concurrently: each
stream keeps one graph run in flight, and the driver queues the BPU tasks of all of them (on a board
with several cores, on whichever core is free). Events order work across streams and time it.

```cpp
struct Binding {                 // one buffer for one input or output of a launch
  size_t index = 0;
  std::shared_ptr<Buffer> buffer;
  uint64_t offset = 0;
};

struct LaunchArgs {              // applied on the stream's thread, in order, before the run
  std::vector<Binding> inputs, outputs;
  std::vector<std::pair<size_t, std::vector<int64_t>>> strides;   // image inputs, by index
  RunOptions run;                // e.g. run.clean_inputs for inputs the CPU just wrote
};

struct StreamOptions {
  int priority = -1;             // libbpu priority for every graph launched here; -1: the graph's own
  std::string name;              // for messages
};

class Stream {
 public:
  explicit Stream(StreamOptions options = {});
  ~Stream();                                   // finishes the queued work; an uncollected failure is dropped
  void launch(Graph& graph, LaunchArgs args = {});
  void host(std::function<void()> fn);
  void record(Event& event);
  void wait(const Event& event);
  void synchronize();
  bool query() const;
  const std::string& name() const;
};

class Event {
 public:
  Event();
  bool query() const;
  void synchronize() const;
  bool failed() const;
  static double elapsedMs(const Event& start, const Event& end);
};
```

| Call | Meaning |
|---|---|
| `launch(graph, args)` | run `graph` after the work queued before, with `args` applied first — so consecutive launches of one graph can each use their own buffers |
| `host(fn)` | run `fn` on the stream's thread after the work queued before. What it throws fails the stream. It may queue more work on this or another stream, but must not wait for this one |
| `record(event)` | `event` completes once the work queued before it is done |
| `wait(event)` | hold the work queued after this until `event` (as last recorded, on any stream) is complete; not recorded yet: no wait |
| `synchronize()` | block until everything queued is done; rethrow the first failure since the last call |
| `query()` | is everything queued done? |
| `Event::query()` | has the stream reached the last `record()` of this event? An Event never recorded counts as complete |
| `Event::synchronize()` | block until it has; throws `Error` if the work before it failed |
| `Event::failed()` | did the work before it fail? (false until it completes) |
| `Event::elapsedMs(a, b)` | milliseconds between two completed events, by the host clock when each was reached; `Error` if either was not recorded or not reached |

Copies of an `Event` share one event.

Rules:

- A graph launched on a stream belongs to that stream until the launch has finished: do not call
  anything on it, nor launch it on another stream, before then (wait for an event recorded after the
  launch, or synchronize the stream). The Graph itself must outlive its launches; buffers passed in
  `LaunchArgs` are kept alive by the stream.
- Graphs sharing a Scratch (by default, the graphs of one model) take turns even on different
  streams; give them separate Scratches to run them at the same time.
- Write an input, then `clean()` it (or set `RunOptions::clean_inputs`), before the launch that reads
  it runs. Outputs are invalidated as `RunOptions` says.
- Failures are sticky: once a launch or a host function throws, the stream skips its later launches
  and host functions, marks events it records as failed, and `synchronize()` rethrows the first
  failure — after which the stream is usable again. A stream that waits on a failed event fails too.

```cpp
// Two copies of a graph, each with its own Scratch and stream: their runs overlap.
bpurt::GraphOptions oa, ob;
oa.scratch = bpurt::Scratch::create();
ob.scratch = bpurt::Scratch::create();
bpurt::Graph a(model, name, oa), b(model, name, ob);
bpurt::Stream sa({-1, "even"}), sb({-1, "odd"});

bpurt::Event start, bDone, end;
sa.record(start);
for (size_t k = 0; k < frames.size(); ++k) {   // each frame: its own input and output Buffers
  bpurt::LaunchArgs args;
  args.inputs = {{0, frames[k].in}};
  args.outputs = {{0, frames[k].out}};
  args.run.clean_inputs = true;               // the CPU filled frames[k].in
  if (k % 2) sb.launch(b, args);
  else sa.launch(a, args);
}
sb.record(bDone);
sa.wait(bDone);                                // sa goes on once sb is done too
sa.record(end);
sb.synchronize();
sa.synchronize();                              // a failure on sb fails sa too, through bDone
double ms = bpurt::Event::elapsedMs(start, end);
```

## Device

`bpurt/stream.h`

```cpp
struct DeviceInfo {
  std::string board;                 // model name from the device tree, e.g. "... RDK S100P ..."
  uint32_t cores = 0;                // BPU cores
  std::vector<std::string> marches;  // code bpurt runs here: {"nash-m", "nash-e"} or {"nash-p"}
};
DeviceInfo device();
```

---

## BPU memory and load

`bpurt/status.h` — read from files only: nothing is allocated, nothing is submitted. This header,
and the code behind it, depend on the C++ standard library alone, so tools that only watch the BPU
build without the hobot SDK (`bputop` links nothing else).

```cpp
struct IonRegion { std::string name; uint64_t size = 0; };   // "ion_carveout", "ion_cma", ...

struct BpuMemoryUser {
  int pid = 0;
  std::string name;       // /proc/<pid>/comm
  std::string user;       // login name, or the uid as a number
  uint64_t bytes = 0;     // ION buffers this process holds; shared ones count here in full
  uint32_t buffers = 0;
  bool uses_bpu = false;  // has a BPU device open: it submits work, not just holds memory
};

struct BpuMemory {
  std::vector<IonRegion> regions;   // every ION region, in device-tree order
  uint64_t capacity = 0;            // the regions BPU memory comes from (on-chip SRAM excluded)
  uint64_t largest_region = 0;      // where one allocation cannot span regions (S600), the largest graph
  bool spans_regions = false;       // one allocation may be pieced from several regions (S100 / S100P)
  uint64_t used = 0;                // held by the processes in `users`, each buffer once
  uint64_t free = 0;                // capacity - used (an upper bound)
  std::vector<BpuMemoryUser> users; // largest first
  bool complete = false;            // every process was inspected (true when run as root)
};

BpuMemory bpuMemory(const std::string& proc = "/proc", const std::string& device_tree = "/proc/device-tree");
uint64_t bpuMemoryOf(int pid, const std::string& proc = "/proc");
```

Every BPU buffer — a model's weights, a runtime's inputs, outputs and scratch — is an ION buffer, and
the kernel shows each one a process holds as a dma-buf in `/proc/<pid>/fdinfo` (size, exporter `ion`)
and, while mapped, in `/proc/<pid>/maps`. Summing those, each buffer once, gives what is in use
without allocating anything. The alternative, allocating until nothing is left, makes other processes'
allocations fail meanwhile, and ION's error path for a failed multi-region allocation can crash the
kernel. Not seen: buffers a kernel driver holds for itself (camera and codec pipelines allocate some
inside the kernel), and — unless running as root — processes of other users; `free` is therefore an
upper bound. `bpuMemory()` is cheap (a few ms with a few hundred processes) and safe to call any time,
from any process. `bpuMemoryOf(pid)` is exact for the process itself: what a model took is the
difference before and after loading it. The path arguments are for tests.

```cpp
struct BpuCore {
  int index = 0;
  int load = -1;          // percent busy, averaged by the driver over about the last second
  int queue_free = -1;    // free slots in the core's hardware queue
  std::string power;      // "active" or "suspended"
  uint64_t freq = 0;      // the frequency the governor last set, Hz
  uint64_t min_freq = 0, max_freq = 0;
  std::string governor;   // "performance", "simple_ondemand", ...
};

struct BpuStatus {
  std::string board;      // /proc/device-tree/model
  int load = -1;          // all cores, percent
  std::vector<BpuCore> cores;
  double temp_c;          // the BPU's thermal sensor, degrees Celsius (NaN if none)
};

BpuStatus bpuStatus(const std::string& sys = "/sys", const std::string& device_tree = "/proc/device-tree");
```

`bpuStatus()` reads the BPU's load and clocks from sysfs: `-1` / `0` / `""` / NaN where the board does
not say. Only attributes that read a counter under the driver's lock are used; the ones that walk the
driver's task or user lists, query the firmware, or wake the BPU to read its clock are left alone.

## Timeline

`bpurt/trace.h` — what ran where, in the Chrome trace event format: open the file in Perfetto
(ui.perfetto.dev) or chrome://tracing.

```cpp
void traceStart(const std::string& path);   // a trace already in progress is written first
void traceStop();                           // write and stop; nothing when not recording;
                                            // Error if the file cannot be written
bool tracing();
```

Set `BPURT_TRACE=<file.json>` to trace a whole process (written at exit), or call `traceStart()` /
`traceStop()` around the part of interest. Recorded:

- every graph run, on the thread that finished it, from `submit()` to the end of `wait()`;
- every BPU node, from its submission to its completion, on a track per BPU core (a node compiled for
  several cores shows on each of them);
- every run of CPU nodes between BPU segments, on the thread that ran it, named by its operators;
- stream host functions and the time a stream spent waiting for an event.

BPU times are what the host saw: queueing behind other work on the core is included. Recording stops
after `BPURT_TRACE_MAX` events (default 2,000,000), noted in the file. Off, tracing costs one relaxed
atomic load per step.

---

## OpenCV

`bpurt/opencv.h` — `cv::Mat` images whose pixels are BPU memory, so OpenCV writes them in place and a
graph reads the same bytes, with no copy between the two (like `cv::cuda::GpuMat` without the upload).
Header-only; include it after OpenCV's core header. bpurt itself does not link OpenCV. Works with
OpenCV 4 and 5.

```cpp
namespace bpurt::cv {
::cv::MatAllocator* allocator();
::cv::Mat mat(int rows, int cols, int type);
::cv::Mat matFor(const TensorInfo& t);
std::pair<std::shared_ptr<Buffer>, uint64_t> bufferOf(const ::cv::Mat& m);
void bindInput(Graph& g, size_t i, const ::cv::Mat& m);
void bindOutput(Graph& g, size_t i, const ::cv::Mat& m);
void clean(const ::cv::Mat& m);
void invalidate(const ::cv::Mat& m);
}
```

| Function | Meaning |
|---|---|
| `allocator()` | the `cv::MatAllocator` whose Mats live in BPU memory (each holds a Buffer, released with the last Mat sharing it). One per process, never destroyed. `cv::Mat::setDefaultAllocator(bpurt::cv::allocator())` makes every new Mat one, e.g. `cv::resize`'s output |
| `mat(rows, cols, type)` | a `rows × cols` Mat of `type` (`CV_8UC3`, …) in BPU memory, rows packed |
| `matFor(t)` | a Mat over BPU memory laid out as a graph's tensor: an image tensor `[1, H, W, C]` (or `[H, W, C]`, `[H, W]`) becomes an `H × W` Mat of C channels with the tensor's own row stride, so it binds to the tensor as it is. Tensors with strides given at run time get the tightest rows. `Error` for a tensor that is not an image, or whose pixels or channels are not packed |
| `bufferOf(m)` | the Buffer a Mat's pixels lie in, and the offset of its first pixel (ROIs included); `Error` for a Mat in ordinary memory or one that runs past its buffer |
| `bindInput(g, i, m)`, `bindOutput(g, i, m)` | bind a Mat in BPU memory to tensor `i` without a copy. The shape, element type and layout must be the tensor's; strides the tensor takes at run time are set from the Mat's step (inputs only) |
| `clean(m)` | write the CPU's caches over a Mat's pixels back (after the CPU wrote them) |
| `invalidate(m)` | drop the CPU's cache lines over a Mat's pixels (after the BPU wrote them) |

Views of a Mat in BPU memory (ROIs, rows) share its memory; `bufferOf()` finds it for any of them.
`Graph::run` cleans and invalidates the tensors bound to the graph, as `RunOptions` says.

```cpp
#include <opencv2/imgproc.hpp>
#include <bpurt/opencv.h>

cv::Mat in = bpurt::cv::matFor(g.input(0));   // the input's own layout, padding included
cv::resize(frame, in, in.size());             // OpenCV writes BPU memory directly
bpurt::cv::bindInput(g, 0, in);               // the graph reads those bytes
bpurt::RunOptions o;
o.clean_inputs = true;                        // write the CPU's caches back first
g.run(o);

// A Y plane that is a ROI of a wider frame (W + 64 bytes a row, a multiple of the alignment):
// the row stride, given at run time, is taken from the Mat's step.
cv::Mat wide = bpurt::cv::mat(H, W + 64, CV_8UC1);
bpurt::cv::bindInput(g, 0, wide(cv::Rect(0, 0, W, H)));
```

## Matrix multiply on the BPU (ops.h)

`bpurt/ops.h` — `bpurt::ops`, a small BLAS: int8 matrix multiply on the BPU's tensor engine, every
element of the result the exact int32 sum. The board has no compiler, so the BPU half is a pack of
tile graphs compiled offline (`gemm_<march>.hbm`, installed in `<prefix>/share/bpurt/ops`); any
size is served by tiling, and sizes the BPU would not win run on the CPU.

```cpp
namespace bpurt::ops {
enum class Device { Auto, Bpu, Cpu };
struct GemmOptions { Device device = Device::Auto; int cpu_threads = 0; };

void gemmS8S32(int64_t M, int64_t N, int64_t K, const int8_t* A, int64_t lda,
               const int8_t* B, int64_t ldb, int32_t* C, int64_t ldc, const GemmOptions& o = {});

struct GemmReport { Device device; std::string tile; int64_t launches;
                    double estimate_ms, total_ms, bpu_ms, stage_ms, store_ms, wait_ms; };
const GemmReport& lastGemm();            // what the last call on this thread did

struct GemmKernels { bool found; std::string path, march, why_not; uint64_t bytes;
                     struct Tile { std::string graph; int64_t m, k, n; double ms; };
                     std::vector<Tile> tiles; };
const GemmKernels& gemmKernels();        // the pack, loaded on first use

struct GemmEstimate { double bpu_ms, cpu_ms; std::string tile; int64_t launches; };
GemmEstimate estimateGemm(int64_t M, int64_t N, int64_t K, int cpu_threads = 0);

void releaseGemmBuffers();               // free the BPU memory kept between calls
}
```

| | |
|---|---|
| `gemmS8S32` | `C[m][n] = Σ_k A[m][k] · B[k][n]`, row-major with leading dimensions in elements (`lda ≥ K`, `ldb ≥ N`, `ldc ≥ N`). Exact up to K = 131071; past it the sums wrap modulo 2^32 on both devices. Any M, N, K ≥ 0, any alignment, ordinary or BPU memory; C must not overlap A or B. Thread-safe: calls that use the BPU take turns. `Error` for a negative size, a leading dimension shorter than its row, or `Device::Bpu` without the pack |
| `GemmOptions::device` | `Auto`: the device the estimate says is faster (the CPU when the pack is missing). `Bpu` / `Cpu`: that one |
| `GemmOptions::cpu_threads` | threads for the CPU kernel and for the copies around the BPU tiles, the caller included; 0: `BPURT_CPU_THREADS`, else every core the process may run on (at most 16) |
| `lastGemm()` | where the call ran, the tile graph and the number of runs, the estimate, and where the time went: `stage_ms` copying A and B into BPU memory, `store_ms` copying finished tiles into C, `wait_ms` waiting for the BPU with nothing else to do |
| `gemmKernels()` | the pack: `$BPURT_OPS_DIR`, then `<libdir>/../share/bpurt/ops`, file `gemm_<march>.hbm` for a march this board runs, its tiles with the time one run took when the pack was made. `why_not` says what was looked for when nothing was found |
| `estimateGemm()` | the estimate `Auto` decides on, without running anything (`bpu_ms` is infinity without the pack) |

How a call runs on the BPU: one tile shape `Tm × Kc × Tn` is chosen for the whole call; C is cut
into `Tm × Tn` blocks and K into chunks of `Kc` (the last one in the smallest tile that holds the
rest). Each block of A and panel of B is copied into BPU memory, zero-padded, just before the first
tile that reads it, while the BPU runs the tile before; two tiles are in flight, and while one runs
the CPU copies the previous one into C, adding it to what the earlier chunks of K left there. The
pack has 32 tiles: squares of 2048, 1024 and 512, short-and-wide (128 and 256 rows × 2048 columns)
and tall-and-narrow (2048 rows × 128 and 256 columns), each for a ladder of K up to 8192.

```cpp
#include <bpurt/ops.h>

std::vector<int8_t> A(M * K), B(K * N);
std::vector<int32_t> C(M * N);
bpurt::ops::gemmS8S32(M, N, K, A.data(), K, B.data(), N, C.data(), N);
auto& r = bpurt::ops::lastGemm();   // r.device, r.tile, r.total_ms, ...
```

Only on the RDK S100 / S100P. The S600's tensor engine keeps about 16 significant bits once a sum
passes 2^16 (measured with s32 and f32 outputs alike), so it cannot give exact int32 sums; there
`gemmS8S32` runs on the CPU cores.

## hbDNN tensor properties

`bpurt/dnn_compat.h` — bpurt tensor descriptions in the vendor's `hbDNNTensorProperties` form. Code
written against libdnn reads shapes, strides and scales from that struct; this fills it from a
`TensorInfo` the way libdnn describes the same tensor, so such code can switch runtimes without
rewriting its tensor handling. Header-only; it needs only the vendor header for the struct layout
(`<hobot/dnn/hb_dnn.h>`): nothing here calls or links libdnn.

```cpp
int32_t dnnTensorType(DType t);   // HB_DNN_TENSOR_TYPE_*; Error for S4x2 and Unknown
void fillDnnProperties(const TensorInfo& t, hbDNNTensorProperties* p);
```

`fillDnnProperties` sets `validShape`, `stride`, `tensorType`, `alignedByteSize` (`buffer_size`, or
`-1` when strides are given at run time, as libdnn leaves the size open too) and the quantisation
(`NONE`, or `SCALE` with `quantizeAxis` and the scale and zero-point arrays). When `t` has scales,
`p->scale` points into `t`, which must then outlive `p`. `Error` for a tensor with more dimensions than
hbDNN holds.

---

## Environment variables

| Variable | Effect |
|---|---|
| `BPURT_TRACE=file.json` | trace the whole process; the file is written at exit |
| `BPURT_TRACE_MAX=n` | the most events a trace records (default 2,000,000) |
| `BPURT_CPU_THREADS=n` | threads for CPU nodes when `GraphOptions::cpu_threads` is 0 (at most 16); also for `bpurt::ops` when `GemmOptions::cpu_threads` is 0 |
| `BPURT_OPS_DIR=dir` | where `bpurt::ops` looks for its kernel pack (`gemm_<march>.hbm`) before `<libdir>/../share/bpurt/ops` |
| `BPURT_REFUSE=a.hbm:b.hbm` | refuse the files listed (compared by real path), with the reason "listed in BPURT_REFUSE": a program's way around a file bpurt cannot run (the vendor runtime, say) can then be tested with any model |
| `BPURT_TASK_RING=1` | every graph holds one BPU task per core, pointed at each node's descriptor as the node is submitted, instead of one per node and core: fewer of the board's 1022 task ids held (they are shared by every process, and libdnn takes all of a graph's for each run), about 9 µs more per node and core. Unset, a graph falls back to it by itself when the board has too few ids left |

## Command-line tools

Both are installed next to the library; see the [README](../README.en.md#use).

```
bpurt-run info <model.hbm>
bpurt-run perf <model.hbm> [--graph NAME] [--iters N] [--warmup N] [--cores K [--any]] [--threads N] [--trace FILE]

bputop [-d SECONDS] [--once | --json] [--ascii] [--no-color]
```

- **`bpurt-run info`** lists every graph: inputs and outputs, BPU and CPU nodes, the CPU operators,
  and whether bpurt runs it here (and why not), without loading the file into BPU memory.
- **`bpurt-run perf`** loads a graph and runs it on random inputs: latency, one run at a time (min,
  median, mean, max; BPU and CPU medians), then throughput with runs queued back to back on streams.
  With `--cores K` on a board with several BPU cores, a graph compiled for one core runs as K copies,
  one per core, each on its own stream; with `--any` the copies are not placed and each run goes to
  the least busy core (`kAnyCore`), and the runs per core are printed. Defaults: 100 iterations,
  5 warm-up runs.
- **`bputop`** — load per core, clock, temperature, BPU memory and the processes holding it, from
  `bpuStatus()` and `bpuMemory()`. Keys: `q` quit, `s` sort (memory / CPU / pid), `+` / `-` interval,
  `h` help. `-d` sets the refresh interval (0.1 to 60 s, default 1); `--once` prints one snapshot as
  text, `--json` as JSON. Run it with `sudo` to see every process's BPU memory.
