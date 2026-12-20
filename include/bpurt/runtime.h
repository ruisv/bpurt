// bpurt — runs compiled Nash BPU graphs (`.hbm`) without the vendor graph runtime.
//
// The vendor stack runs a model through libdnn, which uses libhbrt4 to parse the file and
// libbpu to talk to the driver. This module replaces the first two with our own code and
// keeps only libbpu, the user-space driver library, through its public header:
//
//   * the .hbm is parsed here (graphs, tensors, nodes, memory spaces, relocations);
//   * the whole file is copied once into BPU memory and relocated, shared by every graph
//     of that file (a decode and a prefill graph linked into one file share their weights);
//   * every BPU node becomes one libbpu task whose descriptor is built here from the file
//     at load time, configured once and then only resubmitted;
//   * the CPU nodes between BPU segments run in-process on our own kernels.
//
// Because it never creates a libhbrt4 instance, it can live in a process that also uses
// libdnn: both keep working.
//
// Limits (the graph's GraphInfo::unsupported says which applies):
//   * nash-m and nash-e code on a one-core board (S100P) and nash-p code on a four-core
//     board (S600), including graphs compiled for several cores;
//   * CPU nodes: native::MatMul (f32, any batch; the vendor's arithmetic or fused, see
//     MatMulKernel), Linear and LayerNorm / LayerNormNoAffine (f32, f16), BlockQuantize and
//     BlockQuantizedTransRhsMatmul, quantize / dequantize, Cast, ReduceSum, Softmax,
//     Resize2dBilinearNHWC, Greater, ScatterND, GatherND, Sort (f32, f16, s8 .. s64; equal
//     values and NaNs placed as the vendor's kernel places them) and views over the same bytes,
//     on the types and layouts their vendor counterparts were compared on (each bit-identical);
//     anything else is refused at load — there is no fallback to the vendor's kernels. Where
//     the vendor's kernel would read or write out of bounds (an index out of range, a Sort row
//     whose NaNs would lead its sorting past the row) run() throws instead;
//   * SPU calls (code the compiler put on the BPU's RISC-V core) in nash-m and nash-p files;
//   * image inputs: NV12 planes whose row strides are given at run time (setInputStrides());
//     no other dynamic shape or stride.
//
// Memory: a model's file is copied into BPU memory, in one block or, when larger than
// LoadOptions::one_block_max, in two: its constants and the rest. The constants cannot be
// split further (the BPU addresses all of them from one base), so a model loads only if a
// block that large is free. Graph inputs and outputs live in Buffers: allocated through
// libbpu, or memory from the vendor's hb_mem allocators (UCP, a decoder's frames) used
// without a copy through Buffer::wrap. A Buffer cannot be handed to libdnn. Caches are
// not kept coherent for you: write a buffer, then clean() it before running; outputs are
// invalidated by run() unless asked not to (or only those RunOptions::invalidate lists).
// The same Buffer can be bound to an input of one graph and an output of another, which is
// how decode and prefill pass their caches back and forth.
//
// Quantised tensors (the s16 inputs, caches and logits of LLM graphs from the vendor's LLM
// toolchain) are described in TensorInfo::scales / zero_points, as libdnn describes them.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bpurt/version.h"

namespace bpurt {

/// The library's version, "major.minor.patch": the one loaded at run time, which may be newer
/// than the BPURT_VERSION a program was compiled against.
const char* version();

namespace detail {
struct Access;   // how the implementation reaches the private halves below
}

class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

enum class DType : uint8_t { Unknown, S4x2, S8, U8, Bool, S16, U16, F16, S32, U32, F32, S64, U64, F64 };
size_t dtypeSize(DType t);       // bytes per element (S4x2: one byte holds two)
const char* dtypeName(DType t);  // "f32", "s16", ...

struct TensorInfo {
  std::string name;
  DType dtype = DType::Unknown;
  std::vector<int64_t> dims;
  /// Bytes from one index to the next, per dimension; -1 where the caller gives the stride
  /// at run time (the row and batch strides of an image plane, see Graph::setInputStrides).
  std::vector<int64_t> strides;
  uint64_t byte_size = 0;         ///< the tensor's size as its type gives it: from the first element
                                  ///< to the end of the last, rounded up (to 256 bytes in the files
                                  ///< seen), but never past its memory space
  uint64_t buffer_size = 0;       ///< bytes a buffer bound to this tensor must hold
                                  ///< (strides given at run time: at the tightest allowed)
  uint64_t offset = 0;            ///< where the tensor starts inside that buffer
  /// The boundary the bound memory (buffer + binding offset) must start on, as the file asks
  /// (bindInput/bindOutput check it); strides given at run time are multiples of it too.
  uint64_t alignment = 0;
  /// Quantisation of the stored values: real = scale * (stored - zero_point). Empty when the
  /// values are stored as they are (every hb_compile model); LLM graphs from the vendor's
  /// LLM toolchain carry one scale per tensor (zero point 0) on their s16 inputs, caches and
  /// logits. Several scales are one per index along `quant_axis` (-1 with one scale). A
  /// tensor whose quantisation this reader cannot decode is refused, not described wrongly.
  std::vector<float> scales;
  std::vector<int32_t> zero_points;
  int quant_axis = -1;
};

struct GraphInfo {
  std::string name;
  std::vector<TensorInfo> inputs, outputs;
  size_t bpu_nodes = 0, cpu_nodes = 0, bpu_tasks = 0, cores = 1;
  uint64_t temporary_bytes = 0;      ///< node-private scratch (shared between nodes)
  uint64_t intermediate_bytes = 0;   ///< tensors passed between BPU and CPU nodes
  std::vector<std::string> cpu_ops;  ///< distinct CPU operators, e.g. "native::MatMul"
  std::vector<std::string> unsupported;   ///< why this module cannot run it; empty: it can
  std::string description;           ///< JSON the toolchain embedded, often empty
};

/// Memory another allocator owns, for Buffer::wrap(): anything from the vendor's hb_mem
/// allocators — UCP's hbUCPMalloc*, a hardware decoder's or the camera's frames. It is mapped
/// for the BPU by its CPU address the way the vendor runtime maps them: the driver asks ION
/// what the buffer is. A buffer whose pages lie in several ION regions takes the same path: on
/// an RDK S100P one of 5184 MiB over two regions gave the same outputs at its start, middle
/// and end, but releasing it made the driver log "Failed to unmap previous" for the BPU's
/// mapping, a line that has preceded a kernel crash on that board. Keep the buffers you wrap
/// within one region. Memory the driver does not know (plain malloc) is refused.
struct ExternalMemory {
  void* data = nullptr;   ///< the owner's CPU address of the first byte
  uint64_t size = 0;
  /// Cache maintenance for a byte range from `data`: write CPU caches back (before the BPU
  /// reads) and drop them (after the BPU wrote). Optional: without them the driver library's
  /// own maintenance is used, which works on mapped hb_mem memory; give the owner's (e.g.
  /// hbUCPMemFlush) where it keeps its own books.
  std::function<void(uint64_t offset, uint64_t length)> clean, invalidate;
  /// Called once the Buffer is gone and the BPU no longer refers to the memory (optional).
  std::function<void()> release;
};

/// BPU memory, mapped for the device. Zero-filled and cache-clean when created.
class Buffer {
 public:
  static std::shared_ptr<Buffer> create(uint64_t size);
  /// Use external memory without copying it: mapped for the BPU for the Buffer's lifetime,
  /// read and written by the CPU through the owner's address. The owner keeps the memory
  /// alive until `release` runs (or the Buffer is destroyed). Several Buffers may wrap parts
  /// of one allocation (the luma and chroma planes of a frame). Throws Error if the driver
  /// cannot map it.
  static std::shared_ptr<Buffer> wrap(ExternalMemory memory);
  /// The live Buffer (made by create() or wrap() in this process) whose memory holds CPU
  /// address `p`, and p's offset in it; nullptr when none does. Memory handed around as a
  /// plain pointer — a numpy array, a cv::Mat (bpurt/opencv.h) — can be bound to a graph
  /// this way without a copy.
  static std::shared_ptr<Buffer> containing(const void* p, uint64_t* offset = nullptr);
  ~Buffer();
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  void* data() const;
  uint64_t size() const;
  /// Write CPU caches back to memory (after the CPU wrote, before the BPU reads).
  void clean(uint64_t offset = 0, uint64_t length = UINT64_MAX) const;
  /// Drop CPU cache lines (after the BPU wrote, before the CPU reads).
  void invalidate(uint64_t offset = 0, uint64_t length = UINT64_MAX) const;
  uint64_t deviceAddress() const;   ///< the BPU's view of data(), for diagnostics

  struct Impl;   // opaque

 private:
  Buffer() = default;
  friend struct detail::Access;
  std::unique_ptr<Impl> impl_;
};

/// Memory for the intermediate and temporary data of graphs that never run at the same
/// time. A model's graphs share one by default; pass the same Scratch to graphs of
/// different models to share across them. It grows to the largest graph attached to it;
/// graphs using one Scratch take turns (run() holds its lock). Temporaries a graph keeps in the
/// S600's on-chip L2 memory (files compiled with max_l2m_size) are not in its Scratch: a process
/// has one L2M, taken when a graph first needs it and given back when the last graph using it
/// goes, and graphs that use it take turns with each other whatever their Scratch.
class Scratch {
 public:
  static std::shared_ptr<Scratch> create();
  ~Scratch();
  uint64_t size() const;   ///< bytes allocated so far (0 before the first run)

  struct Impl;   // opaque

 private:
  Scratch();
  friend struct detail::Access;
  std::unique_ptr<Impl> impl_;
};

struct LoadOptions {
  /// A file that needs at most this many bytes of BPU memory is loaded as one block; a larger
  /// one as two, its constants and the rest, so that no block is much more than the
  /// constants (the host-side address range a block takes is rounded up to a power of two).
  /// 0: always one block.
  uint64_t one_block_max = 1ull << 30;
};

/// One .hbm file: parsed, copied into BPU memory and relocated. Loaded once per process:
/// open() on a path already open returns the same Model (and ignores `options`).
class Model {
 public:
  static std::shared_ptr<Model> open(const std::string& path, const LoadOptions& options = {});
  /// Describe every graph of a file without loading it into BPU memory, including whether it
  /// runs on this board (GraphInfo::unsupported says why not).
  static std::vector<GraphInfo> describe(const std::string& path);
  /// The file's own description, the one the vendor runtime's hbDNNGetHBMDesc returns: the
  /// configuration the vendor's LLM toolchain embeds in a language model (JSON, megabytes),
  /// "" for a file that carries none (every hb_compile model). Read without loading the file.
  static std::string fileDescription(const std::string& path);
  std::string description() const;   ///< the same, for this model
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  const std::string& path() const;
  const std::string& march() const;     ///< "nash-m", ...
  const std::string& toolkit() const;   ///< compiler version that produced the file
  std::vector<std::string> graphNames() const;
  /// Description of a graph, including whether this module can run it. Throws Error for a
  /// name the file does not have.
  GraphInfo info(const std::string& graph) const;
  std::shared_ptr<Scratch> scratch() const;   ///< the scratch this model's graphs share
  uint64_t imageBytes() const;                ///< BPU memory holding the file
  std::vector<uint64_t> imageBlocks() const;  ///< the blocks of it, in bytes

  struct Impl;   // opaque

 private:
  Model();
  friend struct detail::Access;
  std::unique_ptr<Impl> impl_;
};

/// How a graph's f32 native::MatMul CPU nodes are computed.
enum class MatMulKernel {
  /// Bit for bit what the vendor runtime's own kernel computes: each output a sum, in order
  /// of k, of rounded products. Vectorised across outputs, so the order stays the vendor's.
  Stock,
  /// Fused multiply-adds, blocked: faster and no less accurate, but not bit-identical to the
  /// vendor's kernel. It is what BLLM's CPU plugin for the vendor runtime computes, so a
  /// graph run this way matches the vendor runtime with that plugin loaded.
  Fused,
};

/// GraphOptions::core: let each run of a graph compiled for one core go to the core this
/// process has the least work queued on.
constexpr uint32_t kAnyCore = 0xffffffffu;

struct GraphOptions {
  std::shared_ptr<Scratch> scratch;   ///< nullptr: the model's own
  int cpu_threads = 0;    ///< threads for CPU nodes, the caller included. 0: BPURT_CPU_THREADS
                          ///< if set, else by core count (1 below 3, 2 below 12, else 4)
  uint32_t priority = 0;  ///< libbpu task priority, see setPriority()
  /// The BPU core a graph compiled for one core runs on, on a board with several (the S600:
  /// 0..3); 0 elsewhere. To use several cores at once, make one Graph per core, each with its
  /// own Scratch, and run them from separate threads or streams. Graphs compiled for several
  /// cores always run on cores 0..n-1. kAnyCore: each run goes to the core with the fewest
  /// runs of this process queued on it (the graph holds its tasks for every core); several
  /// such graphs, each with its own Scratch, run from threads or streams spread themselves
  /// over the cores. On a board with one core, the same as 0.
  uint32_t core = 0;
  int timeout_ms = 60000; ///< per BPU segment
  MatMulKernel matmul = MatMulKernel::Stock;
};

struct RunOptions {
  /// Write CPU caches of every input back before the run (its whole bound range). Leave it
  /// off when the producer already cleaned them, or when the BPU wrote them.
  bool clean_inputs = false;
  bool invalidate_outputs = true;   ///< drop CPU cache lines of the outputs after the run
  /// With invalidate_outputs: only these outputs (indices); empty means every one. Outputs the
  /// CPU never reads — caches passed from one graph to the next — need no invalidation.
  std::vector<size_t> invalidate;
  /// Per BPU segment, for this run; 0: the graph's GraphOptions::timeout_ms.
  int timeout_ms = 0;
};

struct RunStats {
  double total_ms = 0, bpu_ms = 0, cpu_ms = 0;
  size_t bpu_segments = 0, cpu_regions = 0;
  uint32_t core = 0;   ///< where the graph's one-core BPU nodes ran
};

/// One graph of a Model, ready to run: its task descriptors are built in the constructor,
/// the libbpu tasks are configured at prepare() or the first run(). Not thread-safe: use
/// one Graph from one thread at a time.
class Graph {
 public:
  /// Throws Error listing the reasons when info().unsupported is not empty.
  Graph(std::shared_ptr<Model> model, const std::string& name, GraphOptions options = {});
  ~Graph();
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;

  const GraphInfo& info() const;
  size_t numInputs() const;
  size_t numOutputs() const;
  const TensorInfo& input(size_t i) const;
  const TensorInfo& output(size_t i) const;
  int inputIndex(const std::string& name) const;    ///< -1 when absent
  int outputIndex(const std::string& name) const;

  /// The buffer bound to a tensor. Until one is bound the graph allocates its own, on the
  /// first call to these or to run().
  std::shared_ptr<Buffer> inputBuffer(size_t i);
  std::shared_ptr<Buffer> outputBuffer(size_t i);
  /// Address of the tensor's first element (buffer + binding offset + tensor offset).
  void* inputData(size_t i);
  void* outputData(size_t i);

  /// Bind `buffer` (from `offset` on, at least info().buffer_size bytes) to a tensor. Takes
  /// effect at the next run(), which only rewrites the affected task descriptors. Outputs
  /// must not overlap any other binding of this graph; inputs may share memory.
  void bindInput(size_t i, std::shared_ptr<Buffer> buffer, uint64_t offset = 0);
  void bindOutput(size_t i, std::shared_ptr<Buffer> buffer, uint64_t offset = 0);

  /// Image inputs. A graph compiled for NV12 takes the luma plane [1, H, W, 1] and the
  /// chroma plane [1, H/2, W/2, 2] (u8) as two inputs whose row and batch strides are left to
  /// the caller (-1 in TensorInfo::strides), so that a frame can be used where a decoder or
  /// camera put it: both planes in one Buffer (bind the chroma input at the luma plane's
  /// size), rows padded to the producer's pitch. Give all strides, outermost first, e.g.
  /// {pitch * H, pitch, 1, 1} and {uv_pitch * H / 2, uv_pitch, 2, 1}. Rules, as the vendor
  /// runtime has them: each stride given is a multiple of TensorInfo::alignment (32 bytes in
  /// files for the S100 / S100P, 64 for the S600), a row stride at least the bytes of a row
  /// (and at most 4 MiB, the largest tried), the batch stride at least rows x row stride
  /// (stricter than the vendor runtime, which accepts less than the planes span); the bound
  /// memory then holds batch stride x batch bytes from such a boundary. Until set, an input
  /// uses the tightest strides (row bytes rounded up to the alignment). Throws Error for
  /// strides that break a rule; takes effect at the next run(), which rewrites only the
  /// plane's size and stride register in the task descriptors and checks that the bound
  /// buffer is large enough (one the graph allocated itself is sized for the strides set
  /// before it was made).
  /// Inputs with fixed strides accept exactly those. The padding is never read: outputs are
  /// the same for every stride when the pixels are.
  void setInputStrides(size_t i, const std::vector<int64_t>& strides);
  /// The strides input i runs with: the model's, with those given at run time as last set.
  std::vector<int64_t> inputStrides(size_t i) const;

  /// Configure the libbpu tasks now rather than in the first run().
  void prepare();
  /// Run the graph once and return when it is done. Inputs must have been cleaned.
  /// The same as submit() then wait().
  void run(const RunOptions& options = {});
  /// Start a run and return: the graph's first BPU segment is queued, and wait() does the
  /// rest — any CPU nodes and further BPU segments — then invalidates the outputs. A graph
  /// that is one BPU segment (most vision models) runs entirely while the caller does other
  /// work. Until wait() returns, the graph's buffers belong to the BPU and other graphs on the
  /// same Scratch wait their turn. wait() may be called from another thread than submit(),
  /// but not concurrently with any other call on this Graph.
  void submit(const RunOptions& options = {});
  void wait();
  bool pending() const;   ///< submitted and not yet waited for
  /// After a run failed on the BPU (a timeout, a task the BPU did not finish): take the graph
  /// back into use. Its BPU tasks were cancelled when the run failed; this frees them, and the
  /// next run builds new ones from the same descriptors. Buffers and bindings stay; outputs
  /// hold whatever the failed run left. Not while a run is in flight. Until then, a graph
  /// whose run failed refuses to run again (broken() is true).
  void reset();
  bool broken() const;
  const RunStats& lastRun() const;

  /// libbpu task priority, applied from the next run(): 0 is the lowest, larger values
  /// are taken from the queue first. The driver keeps 8 levels and the hardware 3, so
  /// values above 2 do not overtake 2 inside the BPU. Nodes compiled for several cores, of
  /// graphs on different Scratches, may be on the BPU together when they run at one priority;
  /// one at another priority waits until this process has none in flight, and never
  /// overtakes them (two overlapping at different priorities can wait for each other forever).
  void setPriority(uint32_t priority);
  uint32_t priority() const;

  struct Impl;   // opaque

 private:
  std::unique_ptr<Impl> impl_;
};

/// A libbpu priority for a hobot UCP priority (0..255, as hobot UCP task priorities are given).
uint32_t priorityFromUcp(int ucp_priority);

/// BPU memory this module holds right now (models, buffers, scratch, descriptors).
uint64_t allocatedBytes();

/// Release every libbpu resource this module holds: tasks, memory, the core handle. Runs
/// by itself at process exit (std::atexit), so the driver never has to clean up after us;
/// objects still alive afterwards must not be used. A process killed by a signal skips
/// atexit and leaves the release to the driver, which handles it. On an RDK S100P,
/// processes were killed with SIGKILL or SIGTERM in the middle of a task with an SPU
/// call, 38 times, under bpurt and libdnn alike. None left BPU memory, power state or a
/// slowdown behind, and the next process ran correctly. Turning the signal into a normal
/// exit is still the tidier habit (e.g. a SIGTERM handler that sets a flag the main loop
/// checks).
void shutdown();

}  // namespace bpurt
