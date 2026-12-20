// Shared between model.cc and graph.cc: the private halves of the public classes and the
// plan a graph is built from.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "bpurt/runtime.h"
#include "bpu.h"
#include "cpu_nodes.h"
#include "descriptor.h"
#include "hbm_file.h"
#include "image.h"

namespace bpurt {

struct Buffer::Impl {
  detail::DevMem mem;
  bool external = false;
  ExternalMemory ext;    // external: the owner's cache maintenance (if given) and release
  ~Impl() {
    detail::devFree(mem);
    if (external && ext.release) ext.release();
  }
};

// A lock that can be released by another thread than the one that took it: a graph takes
// its scratch at submit() and gives it back at wait(), wherever that is called.
class Gate {
 public:
  void lock() {
    std::unique_lock<std::mutex> l(m_);
    cv_.wait(l, [&] { return !busy_; });
    busy_ = true;
  }
  void unlock() {
    {
      std::lock_guard<std::mutex> l(m_);
      busy_ = false;
    }
    cv_.notify_one();
  }

 private:
  std::mutex m_;
  std::condition_variable cv_;
  bool busy_ = false;
};

struct Scratch::Impl {
  Gate run;              // held by the graph that is running on this scratch
  std::mutex mu;         // guards the fields below
  uint64_t want = 0;     // the largest need of any graph attached so far
  detail::DevMem mem;
  uint64_t version = 0;  // bumped whenever `mem` moves
  ~Impl() { detail::devFree(mem); }
  void reserve(uint64_t n) {
    std::lock_guard<std::mutex> l(mu);
    if (n > want) want = n;
  }
  // Call with `run` held: no graph is using the old memory while it is replaced.
  void commit() {
    std::lock_guard<std::mutex> l(mu);
    if (want <= mem.size && mem.va) return;
    detail::devFree(mem);
    mem = detail::devAlloc(want, detail::kMemCacheable, "bpurt_scratch");
    ++version;
  }
};

namespace detail {

// hbrt4 leaves 640 KiB of slack on either side of the file copy. Whether the BPU needs it
// was never tested (a fault on a shared board is not worth it), so we keep it.
constexpr uint64_t kImagePad = 0xa0000;
constexpr uint64_t kPage = 4096;
inline uint64_t alignUp(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// A non-constant memory space a graph binds: an input, an output, or a piece of scratch.
struct Slot {
  uint32_t ms = 0;          // memspace index in the file
  uint32_t kind = 0;        // MsKind; an image plane's space counts as an input
  bool image = false;       // a pyramid (NV12 plane) space: strides given at run time, see image.h
  uint64_t size = 0;        // image planes: at the tightest strides
  uint64_t align = 0;       // the file's alignment for the space (0: none given)
  uint64_t scratchOff = 0;  // temporaries and intermediates: where in the scratch
  // A temporary in the BPU's on-chip L2 memory (nash-p): which partition of the L2M arena
  // holds it, and where in it (see L2mArena).
  bool l2m = false;
  uint32_t l2mPart = 0;
  uint64_t l2mOff = 0;
};

// A rank-3 f32 tensor operand of a CPU node. slot -1 = a constant inside the model image.
struct TensorRef {
  int32_t slot = -1;
  uint64_t off = 0;         // from the slot's (or the image constants') start
  int64_t dims[3] = {0, 0, 0};
  int64_t strides[3] = {0, 0, 0};
  uint64_t span = 0;        // bytes from the first element to the end of the last
};

// out[b] = a[b] x b[b] for every b < dims[0]
struct MatMulOp {
  TensorRef out, a, b;
};

// Consecutive MatMuls run batch-parallel: job i runs batch i of every op, in order. Built so
// that no op writes what an earlier op of the region reads or writes, and an op reads an
// earlier op's output only as exactly that tensor (batch i needs batch i alone).
struct Range {
  int32_t slot;
  uint64_t off, len;
};
struct Region {
  std::vector<MatMulOp> ops;
  std::vector<KernelNode> kernels;   // or these, one after another (cpu_nodes.h); never both
  int64_t batch = 0;
  uint64_t work = 0;              // multiply-adds, to decide whether threads pay off
  std::vector<Range> reads, writes;
};

struct Step {
  bool bpu = false;
  uint32_t index = 0;   // BPU: node index in Plan::bpuNodes; CPU: region index
};

struct Plan {
  GraphInfo info;
  uint32_t graph = 0;
  std::vector<Slot> slots;
  std::vector<int32_t> slotOf;     // by memspace index; -1 for constants and on-chip spaces
  std::vector<int32_t> inputSlot, outputSlot;
  std::vector<uint32_t> bpuNodes;  // node indices, in run order
  std::vector<uint32_t> bpuCores;  // per BPU node: the cores it runs on, 0 .. n-1
  std::vector<Region> regions;
  std::vector<Step> steps;
  uint64_t scratchBytes = 0;
  uint32_t l2mParts = 0;           // L2M arena partitions the graph's temporaries need (0: none)
  std::vector<ImageInput> images;  // inputs whose strides are given at run time
};

Plan analyze(const HbmFile& f, uint32_t graph);

// The BPU's on-chip L2 memory (L2M). An S600 (nash-p) has 24 MiB, which the vendor runtime
// takes from hb_mem's SRAM heap as one partition per core (6 MiB each when
// HB_DNN_USER_DEFINED_L2M_SIZES is 6:6:6:6) and maps for every core, so a task on any core
// can use any partition. A graph compiled with max_l2m_size has temporaries there: four of
// them for a four-core graph, each core's task addressing all four. The vendor runtime lays
// a node's L2M temporaries out in the order the node lists them, each in the first partition
// with room for it, packed at the file's alignment, every node starting from the beginning:
// they are scratch, shared by every graph of the process (observed on the S600 with system
// software 5.1.0; analyze() does the same). This module keeps one such arena per process,
// its partitions allocated when a graph first needs them and given back when the last graph
// using them goes; graphs whose runs use it take turns (`run`).
constexpr uint32_t kL2mParts = 4;
constexpr uint64_t kL2mPartBytes = 6ull << 20;

struct L2mArena {
  Gate run;                   // held by the graph whose run is using the arena
  std::mutex mu;              // guards the fields below
  DevMem parts[kL2mParts];
  uint32_t users[kL2mParts] = {0, 0, 0, 0};   // graphs needing each partition
  // Partitions 0 .. n-1 for one more graph, allocated where missing. Throws Error when the
  // board cannot give them (nothing taken then).
  void acquire(uint32_t n);
  void release(uint32_t n);   // that graph is gone
};
L2mArena& l2mArena();

// Where the bytes of a model's file sit in BPU memory. Usually the whole file is one block;
// a large one is loaded as two (see Model::open): the constants on their own, the rest in
// another. Each block keeps the file's bytes in their order and holds one or more whole
// parts the BPU addresses as a unit (a function's instructions, the constants).
struct ImageBlock {
  uint64_t fileOff = 0, len = 0;   // the file bytes [fileOff, fileOff + len) ...
  uint64_t memOff = 0;             // ... start this far into `mem`
  DevMem mem;
};
struct ImageMap {
  std::vector<ImageBlock> blocks;
  // CPU address and, for `core`, device and host IOVA of the file bytes [off, off + len),
  // which must lie inside one block. Throws otherwise.
  MemEntry at(uint64_t off, uint64_t len, uint32_t core) const;
};

// What a CoreBaseAddr(n) register demand becomes: the address the vendor runtime gives a
// task for its peer on core n, 0x2800000 + 0x100000 * (hardware index of core n), observed on
// the S600 (nash-p) for every multi-core graph captured. Empty for a target where it was
// never observed; such graphs are refused.
std::vector<uint64_t> coreBaseValues(const std::string& march);

// Test hook for Model::open (see there): load the whole file, plus a separate copy of the
// constants that everything is pointed at, with the constants in the whole-file block
// zeroed. Shows whether anything reaches the constants other than through their base
// register, without risking an access to unmapped memory.
void setImageCheck(bool on);

// The pieces of a file Model::open loads, as (file offset, length), one block each, and the
// BPU memory a block for `len` file bytes takes.
std::vector<std::pair<uint64_t, uint64_t>> imageLayout(const HbmFile& f, const LoadOptions& options);
uint64_t imageBlockBytes(uint64_t len);

// The SPU side of a node's descriptor (spu.cc): the tables the descriptor's last two memory
// entries hold, which the caller places in BPU memory and points those entries at.
struct SpuParts {
  SpuSpec spec;                         // pid, uid and timeS are set by the caller
  std::vector<uint8_t> vars, table;     // the variable table and the SPU table
  uint32_t varsMem = 0, tableMem = 0;   // their memory entries
};

// The descriptor of BPU node `k` of a plan, for the core `core`: the functions compiled for
// that core, or for a node compiled for one core, its functions placed on `core`. Memory entries of the graph's own spaces are left at address 0 and listed in
// `uses` as (slot, entry) for the caller to fill in. Image planes are described at their
// tightest strides; their stride registers are listed in `strideRegs`. A node that calls SPU
// code needs `spuCode`, the model's copy of the SPU ELF, and `spu` (see SpuParts).
DescriptorSpec nodeDescriptorSpec(const HbmFile& f, const Plan& plan, size_t k, uint32_t core, const ImageMap& image,
                                  const std::vector<uint64_t>& coreBase,
                                  std::vector<std::pair<int32_t, uint32_t>>* uses,
                                  std::vector<StrideRegUse>* strideRegs = nullptr,
                                  const MemEntry* spuCode = nullptr, SpuParts* spu = nullptr);

// Why the SPU calls of node `n` cannot be run; "" when they can, or when it makes none.
std::string checkSpuCalls(const HbmFile& f, const Node& n);
// Append the SPU entries of node `n` (which checkSpuCalls passed) to `s`: those of the calls
// the task of core `fnCore` makes (core 0 for a node compiled for one core, wherever it runs).
// Fills `sp`.
void addSpuEntries(const HbmFile& f, const Node& n, uint32_t fnCore, const MemEntry& spuCode, DescriptorSpec* s, SpuParts* sp);

// The process's copy of an SPU ELF: one copy for each BPU core of the board, copy k at
// block.memOff + k * stride (spu.cc says why).
struct SpuCode {
  ImageBlock block;
  uint64_t stride = 0;
  uint32_t copies = 0;
};
// Where the copy of the SPU ELF that `core` runs is.
MemEntry spuCodeEntry(const SpuCode& code, uint32_t core);

// The memory SPU calls use is made once per process and content, and kept until the process
// exits (spu.cc says why): the copies of an SPU ELF with these bytes, and a block holding a
// variable table at offset 0 and an SPU table at kPage. Thread-safe.
const SpuCode& spuCodeCopy(const std::vector<uint8_t>& elf);
const DevMem& spuTablesCopy(const std::vector<uint8_t>& vars, const std::vector<uint8_t>& table);
uint64_t spuKeptBytes();   // what those hold

}  // namespace detail

struct Model::Impl {
  std::string path;
  std::unique_ptr<detail::HbmFile> file;
  detail::ImageMap image;
  // The process's copies of the file's SPU ELF, when it has one (spu.cc; never freed before exit).
  const detail::SpuCode* spuCode = nullptr;
  std::vector<uint64_t> coreBase;   // see coreBaseValues()
  std::shared_ptr<Scratch> scratch;
  std::mutex mu;
  std::map<uint32_t, std::shared_ptr<const detail::Plan>> plans;

  uint32_t graphIndex(const std::string& name) const;
  std::shared_ptr<const detail::Plan> plan(uint32_t graph);
  // CPU address of a byte of the loaded file
  uint8_t* cpu(uint64_t fileOff) const { return reinterpret_cast<uint8_t*>(image.at(fileOff, 1, 0).va); }
  ~Impl() {
    for (auto& b : image.blocks) detail::devFree(b.mem);
  }
};

namespace detail {
struct Access {
  static Model::Impl& of(const Model& m) { return *m.impl_; }
  static Buffer::Impl& of(const Buffer& b) { return *b.impl_; }
  static Scratch::Impl& of(const Scratch& s) { return *s.impl_; }
};
}  // namespace detail

}  // namespace bpurt
