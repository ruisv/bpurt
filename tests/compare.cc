// bpurt_compare — bpurt against the vendor runtime (libdnn), on the board.
//
// Runs graphs through both and compares every output byte, times either one, soaks ours,
// and checks that a high-priority graph gets through while a low-priority one runs.
//
//   bpurt_compare <model.hbm> <graph>[,<graph>...] [mode] [options]
//
// modes (default --check):
//   --check         run each graph once with seeded inputs; compare all outputs
//   --pingpong K    K steps per graph, each feeding the outputs back into the inputs of
//                   the same shape (how decode passes its caches on); compare every step
//   --chain         graph 1, then graph 2 reading graph 1's outputs (shared buffers, matched
//                   by shape), then graph 1 again; compare all three
//   --time N        time N back-to-back runs of each graph in one engine (--engine own|dnn)
//   --soak N        ours only: N runs of each graph, every output compared with the first
//                   run's; the BPU memory and tasks the module holds, and the dma-buf memory
//                   the kernel counts for the process, compared before and after
//   --prio <short.hbm> <short_graph> [--secs S]
//                   run the first graph in a loop at the lowest priority and measure the
//                   latency of the short graph at the lowest and at the highest (ours: libbpu
//                   level 2; with --engine dnn: UCP 255; --top P to choose)
//   --info          describe the graphs (parse only)
//   --leak          ours only: run each graph once, then exit with the model, graphs and
//                   buffers still alive, leaving their release to the exit handler
//   --fail          ours only, first graph: make loading and running fail (missing file,
//                   truncated file, unknown graph, and BPU memory or task allocations that
//                   fail while loading, while building the graph and in its first run, made
//                   to fail by the module's test hooks rather than by running the board out
//                   of memory); after each failure nothing may stay held, and the graph must
//                   still run bit-identically. Then exits like --leak. Writes half the model
//                   file to --tmp.
//   --fits N        exit 0 when N blocks the size a load of the model asks for and one more
//                   of 1 GiB can be allocated together (then freed), 3 when not: a check before
//                   loading a large model. Run it under the lock, with no load in flight.
//   --bad-strides   ours only, first graph, which must have an image input: strides that break
//                   a rule, and a buffer too small for the strides set, must be refused with an
//                   Error, leave the graph as it was, and the graph must still run bit-identically.
//   --wrap-regions [MiB]
//                   ours only, first graph (no image inputs): its inputs and outputs placed in
//                   one external buffer (hbUCPMallocCached) larger than the largest ION region,
//                   which ION pieces together from several regions (RDK S100 / S100P), near its
//                   start, middle and end; each placement's outputs must equal a run on the
//                   graph's own buffers. Size: the largest region + 64 MiB unless given.
//                   CAUTION: such a buffer takes ION's scatter-gather path and the driver's
//                   by-handle mapping, the path behind the kernel crashes the board notes record.
//                   Refuses to start unless run as root on an idle board. Not part of any script.
//
// options:
//   --engine both|own|dnn   both (default): libdnn and ours in this process, libdnn first,
//                           and libdnn again afterwards to show it still works
//   --separate              libdnn in a child process instead (for models too large to hold twice)
//                           Implied for a file with L2M temporaries (S600 max_l2m_size builds):
//                           libdnn holds the L2M until its process ends. For such a file
//                           HB_DNN_USER_DEFINED_L2M_SIZES is set to 6:6:6:6 unless already set.
//   --plugin PATH           HB_NN_CUSTOM_LIB_PATH for libdnn (CPU kernels for its CPU nodes)
//   --desc                  the file's own description against libdnn's hbDNNGetHBMDesc
//   --threads N             CPU threads for our engine (0: default)
//   --core N                the BPU core graphs compiled for one core run on (boards with several)
//   --seed S                input seed (default 1)
//   --tmp DIR               where reference outputs are written (default $TMPDIR or /tmp)
//   --hold                  libdnn: release a task only after the next one is submitted
//   --dnn-prio P            libdnn: UCP priority (0..255)
//   --one-block-max MB      ours: load the file as one block up to this size, else as two
//                           (bpurt::LoadOptions; default its default, 0: always one)
//   --image-check           ours: run on a separate copy of the constants with the ones in
//                           the file's own block zeroed (shows that the BPU reaches the
//                           constants only through their base register)
//   --strides SPEC          image inputs (row and batch strides given at run time, NV12 planes):
//                           "ROW[/BATCH],ROW[/BATCH],..." per image input in order, the last entry
//                           serving the rest; BATCH defaults to rows x ROW. Both engines use it.
//                           Given again, --soak cycles through all the layouts, run by run.
//                           Without it: the tightest strides (row bytes rounded up to 32).
//   --one-buffer            each pair of image inputs (luma, chroma) in one allocation, the
//                           chroma plane right after the luma plane, as a decoder hands out NV12
//
// Exit status: 0 when every comparison is bit-identical, 1 otherwise, 2 on usage errors.
#include <hb_bpu_mem.h>
#include <hobot/dnn/hb_dnn.h>
#include <hobot/hb_ucp.h>
#include <hobot/hb_ucp_sys.h>
#include <dirent.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "bpurt/status.h"
#include "bpurt/runtime.h"
#include "bpurt/dnn_compat.h"
#include "bpu.h"        // the module's test hooks, for --fail
#include "internal.h"   // ... and for --image-check

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

[[noreturn]] void die(const std::string& m) {
  std::fprintf(stderr, "bpurt_compare: %s\n", m.c_str());
  std::exit(2);
}

// ---------------------------------------------------------------- tensor views

enum class Kind { F32, F16, Int, Bool };

struct View {
  std::vector<int64_t> dims, strides;
  size_t elem = 0;
  Kind kind = Kind::Int;
  uint8_t* base = nullptr;

  // Calls f(pointer, bytes) for each run of contiguous valid bytes.
  template <class F>
  void rows(F f) const {
    size_t inner = elem;
    int k = (int)dims.size();
    while (k > 0 && (dims[k - 1] == 1 || strides[k - 1] == (int64_t)inner)) inner *= (size_t)dims[--k];
    size_t outer = 1;
    for (int j = 0; j < k; ++j) outer *= (size_t)dims[j];
    for (size_t i = 0; i < outer; ++i) {
      size_t idx = i, off = 0;
      for (int j = k; j-- > 0;) {
        off += (idx % (size_t)dims[j]) * (size_t)strides[j];
        idx /= (size_t)dims[j];
      }
      f(base + off, inner);
    }
  }
  bool sameShape(const View& o) const { return dims == o.dims && strides == o.strides && elem == o.elem && kind == o.kind; }
};

void fill(const View& v, uint32_t seed) {
  uint32_t st = 2463534242u ^ (seed * 2654435761u);
  auto next = [&] {
    st ^= st << 13;
    st ^= st >> 17;
    st ^= st << 5;
    return st;
  };
  v.rows([&](uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; i += v.elem) {
      switch (v.kind) {
        case Kind::F32: {
          const float x = (float)((double)(next() >> 8) / 16777216.0 * 0.2 - 0.1);
          std::memcpy(p + i, &x, 4);
          break;
        }
        case Kind::F16: {   // +-[0.03, 0.06)
          const uint16_t h = (uint16_t)(((next() >> 31) << 15) | (10u << 10) | (next() & 0x3ff));
          std::memcpy(p + i, &h, 2);
          break;
        }
        case Kind::Bool: p[i] = (uint8_t)(next() & 1); break;
        case Kind::Int: {
          std::memset(p + i, 0, v.elem);
          p[i] = (uint8_t)(next() % 8);
          break;
        }
      }
    }
  });
}

std::vector<uint8_t> gather(const View& v) {
  std::vector<uint8_t> out;
  v.rows([&](uint8_t* p, size_t n) { out.insert(out.end(), p, p + n); });
  return out;
}

Kind kindOf(bpurt::DType t) {
  using bpurt::DType;
  if (t == DType::F32) return Kind::F32;
  if (t == DType::F16) return Kind::F16;
  if (t == DType::Bool) return Kind::Bool;
  return Kind::Int;
}

// ---------------------------------------------------------------- image inputs

// How the image inputs (row and batch strides given at run time) are laid out; see --strides
// and --one-buffer.
struct Layout {
  std::string spec;
  bool oneBuffer = false;
};

bool runTimeStrides(const std::vector<int64_t>& strides) {
  for (int64_t s : strides)
    if (s < 0) return true;
  return false;
}

// The strides of image input number `which` (counting image inputs only) under `spec`;
// without one, the tightest: row bytes rounded up to the plane's alignment.
std::vector<int64_t> imageStrides(const std::vector<int64_t>& dims, std::vector<int64_t> s, const std::string& spec, size_t which,
                                  uint64_t align) {
  if (dims.size() != 4 || s.size() != 4 || s[0] >= 0 || s[1] >= 0 || s[2] < 0 || s[3] < 0 || !align)
    die("an input with run-time strides that is not an image plane");
  const int64_t a = (int64_t)align;
  int64_t row = (dims[2] * s[2] + a - 1) / a * a, batch = -1;
  if (!spec.empty()) {
    std::vector<std::string> e;
    for (size_t p = 0; p <= spec.size();) {
      size_t q = spec.find(',', p);
      if (q == std::string::npos) q = spec.size();
      e.push_back(spec.substr(p, q - p));
      p = q + 1;
    }
    const std::string& x = e[std::min(which, e.size() - 1)];
    const size_t sl = x.find('/');
    row = std::stoll(x.substr(0, sl));
    if (sl != std::string::npos) batch = std::stoll(x.substr(sl + 1));
  }
  s[1] = row;
  s[0] = batch > 0 ? batch : dims[1] * row;
  return s;
}

std::string stridesText(const std::vector<int64_t>& s) {
  std::string t;
  for (int64_t x : s) t += (t.empty() ? "" : ",") + std::to_string(x);
  return "[" + t + "]";
}

// ---------------------------------------------------------------- engines

class Engine {
 public:
  virtual ~Engine() = default;
  virtual const char* name() const = 0;
  virtual size_t nIn(int g) = 0;
  virtual size_t nOut(int g) = 0;
  virtual std::string inName(int g, size_t i) = 0;
  virtual std::string outName(int g, size_t i) = 0;
  virtual View in(int g, size_t i) = 0;
  virtual View out(int g, size_t i) = 0;
  virtual void cleanIn(int g, size_t i) = 0;
  virtual void run(int g) = 0;   // outputs are CPU-readable afterwards
  // in_i of graph `g` and out_j trade buffers
  virtual void swapPairs(int g, const std::vector<std::pair<size_t, size_t>>& pairs) = 0;
  // in_i of graph `to` reads the buffer of out_j of graph `from`
  virtual void feed(int from, int to, const std::vector<std::pair<size_t, size_t>>& pairs) = 0;
  virtual void setPriority(int p) = 0;   // for every graph of the engine
};

View ownView(const bpurt::TensorInfo& t, void* p, const std::vector<int64_t>& strides) {
  View v;
  v.dims = t.dims;
  v.strides = strides;
  v.elem = bpurt::dtypeSize(t.dtype);
  v.kind = kindOf(t.dtype);
  v.base = static_cast<uint8_t*>(p);
  return v;
}

bpurt::LoadOptions gLoad;   // --one-block-max
// --wrap: every input and output of our graphs lives in memory from the vendor's UCP
// allocator, imported with Buffer::wrap (zero copy), kept coherent with hbUCPMemFlush.
// --async: each run is submit() here and wait() on another thread.
bool gWrap = false, gWrapPlain = false, gAsync = false;
uint32_t gCore = 0;   // --core: where graphs compiled for one core run

std::shared_ptr<bpurt::Buffer> wrapUcp(uint64_t size) {
  auto* m = new hbUCPSysMem{};
  if (hbUCPMallocCached(m, size, 0) != 0) die("hbUCPMallocCached failed");
  std::memset(m->virAddr, 0, size);
  hbUCPMemFlush(m, HB_SYS_MEM_CACHE_CLEAN);
  bpurt::ExternalMemory e;
  e.data = m->virAddr;
  e.size = size;
  // hbUCPMemFlush works on the whole allocation; the range is a hint we may ignore. With
  // --wrap-plain the module's default maintenance (the driver library's) is used instead.
  if (!gWrapPlain) {
    e.clean = [m](uint64_t, uint64_t) { hbUCPMemFlush(m, HB_SYS_MEM_CACHE_CLEAN); };
    e.invalidate = [m](uint64_t, uint64_t) { hbUCPMemFlush(m, HB_SYS_MEM_CACHE_INVALIDATE); };
  }
  e.release = [m]() {
    hbUCPFree(m);
    delete m;
  };
  return bpurt::Buffer::wrap(std::move(e));
}

class OwnEngine : public Engine {
 public:
  OwnEngine(const std::string& path, const std::vector<std::string>& graphs, int threads, const Layout& layout = {}) {
    const auto t = Clock::now();
    model_ = bpurt::Model::open(path, gLoad);
    std::string blocks;
    for (uint64_t b : model_->imageBlocks()) blocks += (blocks.empty() ? "" : " + ") + std::to_string(b >> 20) + " MiB";
    std::printf("[own] loaded %s (%s, %.0f MB in %s) in %.0f ms\n", path.c_str(), model_->march().c_str(),
                model_->imageBytes() / 1048576.0, blocks.c_str(), msSince(t));
    // Where the blocks landed: the host-side IOVA is what gets rounded to a power of two.
    for (const auto& b : bpurt::detail::Access::of(*model_).image.blocks) {
      std::printf("[own]   block of %llu MiB: device %#llx, host", (unsigned long long)(b.mem.size >> 20),
                  (unsigned long long)b.mem.coreDev[0]);
      for (uint32_t c = 0; c < std::min(bpurt::detail::coreCount(), bpurt::detail::kMaxCores); ++c)
        std::printf(" %#llx", (unsigned long long)b.mem.coreHost[c]);
      std::printf("\n");
    }
    for (const auto& n : graphs) {
      bpurt::GraphOptions o;
      o.cpu_threads = threads;
      o.core = gCore;
      // With a CPU-kernel plugin, libdnn's MatMul is the plugin's fused one.
      if (std::getenv("HB_NN_CUSTOM_LIB_PATH")) o.matmul = bpurt::MatMulKernel::Fused;
      const auto t1 = Clock::now();
      g_.push_back(std::make_unique<bpurt::Graph>(model_, n, o));
      const auto& i = g_.back()->info();
      if (gWrap) {   // image inputs: sized for their strides in layOut()
        for (size_t k = 0; k < i.inputs.size(); ++k)
          if (!runTimeStrides(i.inputs[k].strides)) g_.back()->bindInput(k, wrapUcp(i.inputs[k].buffer_size));
        for (size_t k = 0; k < i.outputs.size(); ++k) g_.back()->bindOutput(k, wrapUcp(i.outputs[k].buffer_size));
      }
      std::printf("[own] graph %s: %zu inputs, %zu outputs, %zu BPU nodes, %zu CPU nodes, temporary %.1f MB, "
                  "intermediate %.1f MB; descriptors built in %.1f ms\n",
                  n.c_str(), i.inputs.size(), i.outputs.size(), i.bpu_nodes, i.cpu_nodes, i.temporary_bytes / 1048576.0,
                  i.intermediate_bytes / 1048576.0, msSince(t1));
      layOut(*g_.back(), layout);
    }
  }
  // Strides for the image inputs; with oneBuffer, each luma / chroma pair bound to one Buffer.
  static void layOut(bpurt::Graph& gr, const Layout& layout) {
    size_t img = 0;
    int first = -1;
    uint64_t firstBytes = 0;
    for (size_t i = 0; i < gr.numInputs(); ++i) {
      const auto& t = gr.input(i);
      if (!runTimeStrides(t.strides)) continue;
      const auto st = imageStrides(t.dims, t.strides, layout.spec, img++, t.alignment);
      gr.setInputStrides(i, st);
      const uint64_t bytes = (uint64_t)(st[0] * t.dims[0]);
      std::printf("[own] input %s: strides %s, %llu bytes\n", t.name.c_str(), stridesText(st).c_str(), (unsigned long long)bytes);
      if (!layout.oneBuffer) {   // else the graph makes a buffer that size when first asked
        if (gWrap) gr.bindInput(i, wrapUcp(bytes));
        continue;
      }
      if (first < 0) {
        first = (int)i;
        firstBytes = bytes;
        continue;
      }
      auto b = gWrap ? wrapUcp(firstBytes + bytes) : bpurt::Buffer::create(firstBytes + bytes);
      gr.bindInput((size_t)first, b, 0);
      gr.bindInput(i, b, firstBytes);
      first = -1;
    }
    if (first >= 0) die("--one-buffer needs image inputs in pairs");
  }
  const char* name() const override { return "own"; }
  bpurt::Graph& graph(int g) { return *g_[g]; }
  size_t nIn(int g) override { return g_[g]->numInputs(); }
  size_t nOut(int g) override { return g_[g]->numOutputs(); }
  std::string inName(int g, size_t i) override { return g_[g]->input(i).name; }
  std::string outName(int g, size_t i) override { return g_[g]->output(i).name; }
  View in(int g, size_t i) override { return ownView(g_[g]->input(i), g_[g]->inputData(i), g_[g]->inputStrides(i)); }
  View out(int g, size_t i) override { return ownView(g_[g]->output(i), g_[g]->outputData(i), g_[g]->output(i).strides); }
  void cleanIn(int g, size_t i) override { g_[g]->inputBuffer(i)->clean(); }
  void run(int g) override {
    if (!gAsync) {
      g_[g]->run();
      return;
    }
    g_[g]->submit();
    if (!g_[g]->pending()) die("submit() left nothing pending");
    std::thread waiter([&] { g_[g]->wait(); });
    waiter.join();
  }
  void swapPairs(int g, const std::vector<std::pair<size_t, size_t>>& pairs) override {
    for (const auto& p : pairs) {
      auto bi = g_[g]->inputBuffer(p.first), bo = g_[g]->outputBuffer(p.second);
      g_[g]->bindInput(p.first, bo);
      g_[g]->bindOutput(p.second, bi);
    }
  }
  void feed(int from, int to, const std::vector<std::pair<size_t, size_t>>& pairs) override {
    for (const auto& p : pairs) g_[to]->bindInput(p.first, g_[from]->outputBuffer(p.second));
  }
  void setPriority(int p) override {
    for (auto& g : g_) g->setPriority((uint32_t)p);
  }

 private:
  std::shared_ptr<bpurt::Model> model_;
  std::vector<std::unique_ptr<bpurt::Graph>> g_;
};

#define DNN_CK(x)                                                         \
  do {                                                                    \
    const int32_t rc_ = (x);                                              \
    if (rc_ != 0) die(std::string(#x) + " failed: " + std::to_string(rc_)); \
  } while (0)

size_t dnnElem(int t) {
  switch (t) {
    case HB_DNN_TENSOR_TYPE_S8: case HB_DNN_TENSOR_TYPE_U8: case HB_DNN_TENSOR_TYPE_BOOL8: return 1;
    case HB_DNN_TENSOR_TYPE_S16: case HB_DNN_TENSOR_TYPE_U16: case HB_DNN_TENSOR_TYPE_F16: return 2;
    case HB_DNN_TENSOR_TYPE_S64: case HB_DNN_TENSOR_TYPE_U64: case HB_DNN_TENSOR_TYPE_F64: return 8;
    default: return 4;
  }
}

class DnnEngine : public Engine {
 public:
  DnnEngine(const std::string& path, const std::vector<std::string>& graphs, int prio, bool hold, const Layout& layout = {})
      : prio_(prio), hold_(hold) {
    const char* files[] = {path.c_str()};
    const auto t = Clock::now();
    DNN_CK(hbDNNInitializeFromFiles(&packed_, files, 1));
    std::printf("[dnn] loaded %s in %.0f ms (kernels: %s)\n", path.c_str(), msSince(t),
                std::getenv("HB_NN_CUSTOM_LIB_PATH") ? "plugin" : "stock");
    const auto infos = bpurt::Model::describe(path);
    for (const auto& n : graphs) {
      G g;
      DNN_CK(hbDNNGetModelHandle(&g.h, packed_, n.c_str()));
      // A graph compiled for several cores must be given exactly those (libdnn refuses "any").
      for (const auto& i : infos)
        if (i.name == n && i.cores > 1) g.backend = (1ull << i.cores) - 1;   // HB_UCP_BPU_CORE_0 .. n-1
      int32_t ni = 0, no = 0;
      DNN_CK(hbDNNGetInputCount(&ni, g.h));
      DNN_CK(hbDNNGetOutputCount(&no, g.h));
      g.in.resize(ni);
      g.out.resize(no);
      size_t img = 0;
      int first = -1;
      for (int i = 0; i < ni; ++i) {
        auto& p = g.in[i].properties;
        DNN_CK(hbDNNGetInputTensorProperties(&p, g.h, i));
        g.described.push_back(p);   // as libdnn describes it, before strides are filled in
        std::vector<int64_t> st(p.stride, p.stride + p.validShape.numDimensions);
        if (!runTimeStrides(st)) {
          g.in[i].sysMem = alloc(p.alignedByteSize);
        } else {   // libdnn leaves these strides, and the size, to the caller: -1
          const std::vector<int64_t> dims(p.validShape.dimensionSize, p.validShape.dimensionSize + p.validShape.numDimensions);
          uint64_t align = 0;   // libdnn does not say; the file does
          for (const auto& x : infos)
            if (x.name == n && (size_t)i < x.inputs.size()) align = x.inputs[(size_t)i].alignment;
          st = imageStrides(dims, st, layout.spec, img++, align);
          std::copy(st.begin(), st.end(), p.stride);
          const int64_t bytes = st[0] * dims[0];
          if (!layout.oneBuffer) {
            g.in[i].sysMem = alloc(bytes);
          } else if (first < 0) {
            first = i;
          } else {   // one allocation: the first plane, then this one
            hbUCPSysMem& m0 = g.in[first].sysMem;
            const int64_t b0 = g.in[first].properties.stride[0] * g.in[first].properties.validShape.dimensionSize[0];
            m0 = alloc(b0 + bytes);
            hbUCPSysMem m1 = m0;
            m1.virAddr = static_cast<uint8_t*>(m0.virAddr) + b0;
            m1.phyAddr = m0.phyAddr + (uint64_t)b0;
            m1.memSize = (uint64_t)bytes;
            m0.memSize = (uint64_t)b0;
            g.in[i].sysMem = m1;
            first = -1;
          }
        }
        const char* nm = nullptr;
        g.inNames.push_back(hbDNNGetInputName(&nm, g.h, i) == 0 && nm ? nm : "");
      }
      if (first >= 0) die("--one-buffer needs image inputs in pairs");
      for (int i = 0; i < no; ++i) {
        DNN_CK(hbDNNGetOutputTensorProperties(&g.out[i].properties, g.h, i));
        g.out[i].sysMem = alloc(g.out[i].properties.alignedByteSize);
        const char* nm = nullptr;
        g.outNames.push_back(hbDNNGetOutputName(&nm, g.h, i) == 0 && nm ? nm : "");
      }
      g_.push_back(std::move(g));
    }
  }
  ~DnnEngine() override {
    for (auto& g : g_)
      if (g.held) hbUCPReleaseTask(g.held);
    for (auto& m : owned_) hbUCPFree(&m);
    if (packed_) hbDNNRelease(packed_);
  }
  const char* name() const override { return "dnn"; }
  hbDNNHandle_t handle(int g) { return g_[g].h; }
  const hbDNNTensorProperties& inProps(int g, size_t i) { return g_[g].described[i]; }
  const hbDNNTensorProperties& outProps(int g, size_t i) { return g_[g].out[i].properties; }
  size_t nIn(int g) override { return g_[g].in.size(); }
  size_t nOut(int g) override { return g_[g].out.size(); }
  std::string inName(int g, size_t i) override { return g_[g].inNames[i]; }
  std::string outName(int g, size_t i) override { return g_[g].outNames[i]; }
  View in(int g, size_t i) override { return view(g_[g].in[i]); }
  View out(int g, size_t i) override { return view(g_[g].out[i]); }
  void cleanIn(int g, size_t i) override { DNN_CK(hbUCPMemFlush(&g_[g].in[i].sysMem, HB_SYS_MEM_CACHE_CLEAN)); }
  void run(int gi) override {
    G& g = g_[gi];
    hbUCPTaskHandle_t task = nullptr;
    DNN_CK(hbDNNInferV2(&task, g.out.data(), g.in.data(), g.h));
    hbUCPSchedParam sp;
    HB_UCP_INITIALIZE_SCHED_PARAM(&sp);
    sp.priority = prio_;
    if (g.backend) sp.backend = g.backend;
    DNN_CK(hbUCPSubmitTask(task, &sp));
    if (g.held) {   // as libdnn users often do: release the previous task while this one runs
      hbUCPReleaseTask(g.held);
      g.held = nullptr;
    }
    DNN_CK(hbUCPWaitTaskDone(task, 0));
    if (hold_) g.held = task;
    else hbUCPReleaseTask(task);
    for (auto& o : g.out) DNN_CK(hbUCPMemFlush(&o.sysMem, HB_SYS_MEM_CACHE_INVALIDATE));
  }
  void swapPairs(int gi, const std::vector<std::pair<size_t, size_t>>& pairs) override {
    for (const auto& p : pairs) std::swap(g_[gi].in[p.first].sysMem, g_[gi].out[p.second].sysMem);
  }
  void feed(int from, int to, const std::vector<std::pair<size_t, size_t>>& pairs) override {
    for (const auto& p : pairs) g_[to].in[p.first].sysMem = g_[from].out[p.second].sysMem;
  }
  void setPriority(int p) override { prio_ = p; }

 private:
  struct G {
    hbDNNHandle_t h = nullptr;
    std::vector<hbDNNTensor> in, out;
    std::vector<hbDNNTensorProperties> described;
    std::vector<std::string> inNames, outNames;
    hbUCPTaskHandle_t held = nullptr;
    uint64_t backend = 0;   // 0: any core
  };
  hbUCPSysMem alloc(int64_t n) {
    hbUCPSysMem m{};
    DNN_CK(hbUCPMallocCached(&m, (uint64_t)n, 0));
    std::memset(m.virAddr, 0, (size_t)n);
    DNN_CK(hbUCPMemFlush(&m, HB_SYS_MEM_CACHE_CLEAN));
    owned_.push_back(m);
    return m;
  }
  static View view(const hbDNNTensor& t) {
    const auto& p = t.properties;
    View v;
    for (int d = 0; d < p.validShape.numDimensions; ++d) {
      v.dims.push_back(p.validShape.dimensionSize[d]);
      v.strides.push_back(p.stride[d]);
    }
    v.elem = dnnElem(p.tensorType);
    v.kind = p.tensorType == HB_DNN_TENSOR_TYPE_F32   ? Kind::F32
             : p.tensorType == HB_DNN_TENSOR_TYPE_F16 ? Kind::F16
             : p.tensorType == HB_DNN_TENSOR_TYPE_BOOL8 ? Kind::Bool
                                                        : Kind::Int;
    v.base = static_cast<uint8_t*>(t.sysMem.virAddr);
    return v;
  }
  hbDNNPackedHandle_t packed_ = nullptr;
  int prio_;
  bool hold_;
  std::vector<G> g_;
  std::vector<hbUCPSysMem> owned_;
};

// ---------------------------------------------------------------- recording and comparing

// Output bytes go to a file the first time a scenario runs and are compared with it the
// next time, so the two engines can be in one process or in two.
class Recorder {
 public:
  Recorder(const std::string& file, bool write) : write_(write) {
    f_ = std::fopen(file.c_str(), write ? "wb" : "rb");
    if (!f_) die("cannot open " + file);
  }
  ~Recorder() { std::fclose(f_); }

  void outputs(Engine& e, int g, const std::string& label) {
    size_t same = 0, total = 0;
    uint64_t bytes = 0, digest = 1469598103934665603ull;   // FNV-1a over every output, to compare runs
    for (size_t i = 0; i < e.nOut(g); ++i) {
      const View v = e.out(g, i);
      const std::vector<uint8_t> got = gather(v);
      for (uint8_t c : got) digest = (digest ^ c) * 1099511628211ull;
      bytes += got.size();
      ++total;
      if (write_) {
        const uint64_t n = got.size();
        std::fwrite(&n, 8, 1, f_);
        std::fwrite(got.data(), 1, got.size(), f_);
        continue;
      }
      uint64_t n = 0;
      if (std::fread(&n, 8, 1, f_) != 1) die("reference ended early");
      std::vector<uint8_t> ref(n);
      if (n && std::fread(ref.data(), 1, n, f_) != n) die("reference truncated");
      if (ref == got) {
        ++same;
        continue;
      }
      ++bad_;
      report(e, g, i, v, got, ref);
    }
    if (write_) std::printf("[%s] %s: recorded %zu outputs (%.1f MB), digest %016llx\n", e.name(), label.c_str(), total,
                            bytes / 1048576.0, (unsigned long long)digest);
    else std::printf("[%s] %s: %zu of %zu outputs bit-identical to the reference (%.1f MB compared), digest %016llx\n", e.name(),
                     label.c_str(), same, total, bytes / 1048576.0, (unsigned long long)digest);
  }
  int bad() const { return bad_; }

 private:
  void report(Engine& e, int g, size_t i, const View& v, const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref) {
    if (got.size() != ref.size()) {
      std::printf("   output %zu (%s): %zu bytes, reference %zu\n", i, e.outName(g, i).c_str(), got.size(), ref.size());
      return;
    }
    size_t diff = 0, first = SIZE_MAX;
    double maxAbs = 0;
    for (size_t k = 0; k + v.elem <= got.size(); k += v.elem)
      if (std::memcmp(&got[k], &ref[k], v.elem)) {
        ++diff;
        if (first == SIZE_MAX) first = k / v.elem;
        if (v.kind == Kind::F32) {
          float a, b;
          std::memcpy(&a, &got[k], 4);
          std::memcpy(&b, &ref[k], 4);
          maxAbs = std::max(maxAbs, std::fabs((double)a - b));
        }
      }
    std::printf("   output %zu (%s) DIFFERS: %zu of %zu elements, first at %zu, max abs %g\n", i, e.outName(g, i).c_str(),
                diff, got.size() / v.elem, first, maxAbs);
  }
  FILE* f_;
  bool write_;
  int bad_ = 0;
};

void fillInputs(Engine& e, int g, uint32_t seed, const std::vector<bool>* skip = nullptr) {
  for (size_t i = 0; i < e.nIn(g); ++i) {
    if (skip && (*skip)[i]) continue;
    fill(e.in(g, i), seed * 1000 + (uint32_t)i + 1);
    e.cleanIn(g, i);
  }
}

// Each input paired with the first unused output of the same shape, in order.
std::vector<std::pair<size_t, size_t>> pairByShape(Engine& e, int gIn, int gOut) {
  std::vector<std::pair<size_t, size_t>> pairs;
  std::vector<bool> used(e.nOut(gOut), false);
  for (size_t i = 0; i < e.nIn(gIn); ++i) {
    const View vi = e.in(gIn, i);
    for (size_t j = 0; j < e.nOut(gOut); ++j)
      if (!used[j] && e.out(gOut, j).sameShape(vi)) {
        used[j] = true;
        pairs.push_back({i, j});
        break;
      }
  }
  return pairs;
}

struct Args {
  std::string model;
  std::vector<std::string> graphs;
  std::string mode = "check";
  int count = 1;
  std::string engine = "both";
  bool separate = false, child = false, hold = false;
  std::string plugin, tmp, ref;
  int threads = 0, dnnPrio = 0;
  uint32_t seed = 1;
  std::string shortModel, shortGraph;
  double secs = 5;
  int top = -1;   // --prio: the high priority (default: the highest)
  std::vector<std::string> strides;   // image input layouts (--strides, repeatable)
  bool oneBuffer = false;
  uint64_t wrapMiB = 0;   // --wrap-regions
  Layout layout() const { return {strides.empty() ? std::string() : strides[0], oneBuffer}; }
};

// The scenario both engines go through; `rec` writes or compares.
void scenario(Engine& e, const Args& a, Recorder& rec) {
  if (a.mode == "check") {
    for (size_t g = 0; g < a.graphs.size(); ++g) {
      fillInputs(e, (int)g, a.seed);
      e.run((int)g);
      rec.outputs(e, (int)g, a.graphs[g]);
    }
  } else if (a.mode == "pingpong") {
    for (size_t g = 0; g < a.graphs.size(); ++g) {
      fillInputs(e, (int)g, a.seed);
      const auto pairs = pairByShape(e, (int)g, (int)g);
      if (g == 0) std::printf("[%s] %s: %zu input/output pairs trade buffers after each step\n", e.name(), a.graphs[g].c_str(), pairs.size());
      for (int s = 0; s < a.count; ++s) {
        e.run((int)g);
        rec.outputs(e, (int)g, a.graphs[g] + " step " + std::to_string(s));
        e.swapPairs((int)g, pairs);
      }
    }
  } else if (a.mode == "chain") {
    if (a.graphs.size() != 2) die("--chain takes two graphs");
    fillInputs(e, 0, a.seed);
    e.run(0);
    rec.outputs(e, 0, a.graphs[0]);
    const auto pairs = pairByShape(e, 1, 0);
    std::printf("[%s] %s reads %zu outputs of %s\n", e.name(), a.graphs[1].c_str(), pairs.size(), a.graphs[0].c_str());
    e.feed(0, 1, pairs);
    std::vector<bool> fed(e.nIn(1), false);
    for (const auto& p : pairs) fed[p.first] = true;
    fillInputs(e, 1, a.seed + 1, &fed);
    e.run(1);
    rec.outputs(e, 1, a.graphs[1] + " after " + a.graphs[0]);
    e.run(0);   // its scratch was just used by the other graph
    rec.outputs(e, 0, a.graphs[0] + " again");
  } else {
    die("unknown scenario " + a.mode);
  }
}

// ---------------------------------------------------------------- tensor descriptions

int compareProps(DnnEngine& d, const Args& a) {
  const auto infos = bpurt::Model::describe(a.model);
  int bad = 0, n = 0;
  for (size_t g = 0; g < a.graphs.size(); ++g) {
    const bpurt::GraphInfo* gi = nullptr;
    for (const auto& x : infos)
      if (x.name == a.graphs[g]) gi = &x;
    if (!gi) die("no graph " + a.graphs[g]);
    if (gi->inputs.size() != d.nIn((int)g) || gi->outputs.size() != d.nOut((int)g)) {
      std::printf("[props] %s: tensor counts differ from libdnn\n", gi->name.c_str());
      ++bad;
      continue;
    }
    auto cmp = [&](const bpurt::TensorInfo& t, const hbDNNTensorProperties& ref, const std::string& refName) {
      ++n;
      hbDNNTensorProperties p;
      bpurt::fillDnnProperties(t, &p);
      std::string why;
      if (t.name != refName) why += " name(" + refName + ")";
      if (p.validShape.numDimensions != ref.validShape.numDimensions) why += " rank";
      for (int k = 0; k < ref.validShape.numDimensions && k < HB_DNN_TENSOR_MAX_DIMENSIONS; ++k) {
        if (p.validShape.dimensionSize[k] != ref.validShape.dimensionSize[k]) why += " dim" + std::to_string(k);
        if (p.stride[k] != ref.stride[k]) why += " stride" + std::to_string(k);
      }
      if (p.tensorType != ref.tensorType) why += " type";
      if (p.alignedByteSize != ref.alignedByteSize)
        why += " alignedByteSize(ours " + std::to_string(p.alignedByteSize) + ", libdnn " + std::to_string(ref.alignedByteSize) +
               ", tensor bytes " + std::to_string(t.byte_size) + ")";
      if (p.quantiType != ref.quantiType || p.scale.scaleLen != ref.scale.scaleLen) why += " quantisation";
      for (int k = 0; k < ref.scale.scaleLen && k < p.scale.scaleLen; ++k)
        if (std::memcmp(&p.scale.scaleData[k], &ref.scale.scaleData[k], 4) != 0) why += " scale" + std::to_string(k);
      if (p.quantiType == SCALE) {
        if (p.scale.zeroPointLen != ref.scale.zeroPointLen) why += " zero-point count";
        for (int k = 0; k < ref.scale.zeroPointLen && k < p.scale.zeroPointLen; ++k)
          if (p.scale.zeroPointData[k] != ref.scale.zeroPointData[k]) why += " zero-point" + std::to_string(k);
        if (p.scale.scaleLen > 1 && p.quantizeAxis != ref.quantizeAxis) why += " axis";
      }
      if (!why.empty()) {
        ++bad;
        if (bad <= 8) std::printf("[props] %s %s differs:%s\n", gi->name.c_str(), t.name.c_str(), why.c_str());
      }
    };
    for (size_t i = 0; i < gi->inputs.size(); ++i) cmp(gi->inputs[i], d.inProps((int)g, i), d.inName((int)g, i));
    for (size_t i = 0; i < gi->outputs.size(); ++i) cmp(gi->outputs[i], d.outProps((int)g, i), d.outName((int)g, i));
  }
  std::printf("[props] %d tensors described by both runtimes, %d differ\n", n, bad);
  return bad;
}

// ---------------------------------------------------------------- BPU memory probe

// BPU memory as the kernel counts it for this process: every libbpu allocation is an ION
// dma-buf the process holds open, and /proc/self/fdinfo gives each one's size. Read-only,
// so it can be taken at any time. (Measuring the board's free memory by allocating all of
// it is not used: the blocks allocated last are scattered, the driver maps those through
// a fallback whose release logs "Failed to unmap previous", and an allocation that fails
// with nothing left has been seen to oops the kernel.)
struct DmaBufs {
  uint64_t bytes = 0;
  size_t count = 0;
};
DmaBufs dmaBufs() {
  DmaBufs r;
  DIR* d = opendir("/proc/self/fd");
  if (!d) return r;
  while (const dirent* e = readdir(d)) {
    if (e->d_name[0] == '.') continue;
    char link[64] = {0}, path[64];
    std::snprintf(path, sizeof path, "/proc/self/fd/%.20s", e->d_name);
    if (readlink(path, link, sizeof link - 1) <= 0 || std::strncmp(link, "/dmabuf", 7) != 0) continue;
    std::snprintf(path, sizeof path, "/proc/self/fdinfo/%.20s", e->d_name);
    FILE* f = std::fopen(path, "r");
    char line[128];
    unsigned long long n = 0;
    while (f && std::fgets(line, sizeof line, f))
      if (std::sscanf(line, "size: %llu", &n) == 1) break;
    if (f) std::fclose(f);
    r.bytes += n;
    ++r.count;
  }
  closedir(d);
  return r;
}

// Would `blocks` fit in the BPU memory that is free now? Read, not allocated (see
// include/bpurt/status.h): allocating to find out sends large blocks through ION's scatter-gather
// path, whose failure handling is the one that has crashed the kernel.
bool fitsAll(const std::vector<uint64_t>& blocks) {
  const bpurt::BpuMemory m = bpurt::bpuMemory();
  uint64_t need = 0;
  for (uint64_t b : blocks) {
    need += b;
    if (!m.spans_regions && b > m.largest_region) return false;   // one block, one region (S600)
  }
  std::printf("[fits] %.0f MiB free of %.0f MiB (%s), %.0f MiB needed\n", m.free / 1048576.0, m.capacity / 1048576.0,
              m.complete ? "every process counted" : "this user's processes counted", need / 1048576.0);
  return need <= m.free;
}

void printStats(const char* tag, std::vector<double> v) {
  if (v.empty()) return;
  std::sort(v.begin(), v.end());
  std::printf("%s ms: min %.3f median %.3f p90 %.3f max %.3f (n=%zu)\n", tag, v.front(), v[v.size() / 2], v[v.size() * 9 / 10],
              v.back(), v.size());
}

// ---------------------------------------------------------------- modes

int timeMode(Engine& e, const Args& a) {
  for (size_t g = 0; g < a.graphs.size(); ++g) {
    fillInputs(e, (int)g, a.seed);
    const auto t0 = Clock::now();
    e.run((int)g);
    std::printf("[time] %s %s first run %.1f ms\n", e.name(), a.graphs[g].c_str(), msSince(t0));
    std::vector<double> ms, bpu, cpu;
    for (int i = 0; i < a.count; ++i) {
      const auto t = Clock::now();
      e.run((int)g);
      ms.push_back(msSince(t));
      if (auto* o = dynamic_cast<OwnEngine*>(&e)) {
        bpu.push_back(o->graph((int)g).lastRun().bpu_ms);
        cpu.push_back(o->graph((int)g).lastRun().cpu_ms);
      }
    }
    printStats(("[time] " + std::string(e.name()) + " " + a.graphs[g]).c_str(), ms);
    if (!bpu.empty() && cpu.back() > 0) {
      printStats("[time]   BPU segments", bpu);
      printStats("[time]   CPU regions", cpu);
    }
  }
  // What the process holds once every graph has run: model, scratch, I/O buffers.
  const DmaBufs m = dmaBufs();
  std::printf("[time] %s holds %zu dma-bufs, %.1f MB\n", e.name(), m.count, m.bytes / 1048576.0);
  return 0;
}

// Image inputs of a graph under several layouts (--strides given more than once): the soak
// changes layout before every run, as a stream whose frames come from different producers
// would. Each image input gets a buffer large enough for every layout (with --one-buffer,
// each luma / chroma pair one, the chroma plane rebound right after the luma plane each time),
// so changing layout allocates nothing; the pixels are written again, the same values in the
// new places, and whatever an earlier layout left in the padding stays there.
class Relayout {
 public:
  Relayout(bpurt::Graph& g, const Args& a, uint32_t seed) : g_(g), a_(a), seed_(seed) {
    for (size_t i = 0; i < g.numInputs(); ++i)
      if (runTimeStrides(g.input(i).strides)) images_.push_back(i);
    if (images_.empty() || a.strides.size() < 2) return;
    if (a.oneBuffer && images_.size() % 2) die("--one-buffer needs image inputs in pairs");
    std::vector<uint64_t> most(images_.size(), 0);
    for (const auto& spec : a.strides) {
      std::vector<std::vector<int64_t>> c;
      for (size_t j = 0; j < images_.size(); ++j) {
        const auto& t = g.input(images_[j]);
        c.push_back(imageStrides(t.dims, t.strides, spec, j, t.alignment));
        const uint64_t b = (uint64_t)(c.back()[0] * t.dims[0]);
        if (a.oneBuffer && j % 2) most[j - 1] = std::max(most[j - 1], (uint64_t)(c[j - 1][0] * g.input(images_[j - 1]).dims[0]) + b);
        else if (!a.oneBuffer) most[j] = std::max(most[j], b);
      }
      conf_.push_back(std::move(c));
    }
    for (size_t j = 0; j < images_.size(); ++j)
      if (most[j]) bufs_.push_back(bpurt::Buffer::create(most[j]));
      else bufs_.push_back(nullptr);
  }
  size_t layouts() const { return conf_.size(); }
  void apply(size_t k) {
    const auto& c = conf_[k];
    for (size_t j = 0; j < images_.size(); ++j) {
      g_.setInputStrides(images_[j], c[j]);
      if (!a_.oneBuffer) {
        g_.bindInput(images_[j], bufs_[j]);
      } else if (j % 2) {
        const uint64_t lumaBytes = (uint64_t)(c[j - 1][0] * g_.input(images_[j - 1]).dims[0]);
        g_.bindInput(images_[j - 1], bufs_[j - 1], 0);
        g_.bindInput(images_[j], bufs_[j - 1], lumaBytes);
      }
    }
    for (size_t i : images_) {
      fill(ownView(g_.input(i), g_.inputData(i), g_.inputStrides(i)), seed_ * 1000 + (uint32_t)i + 1);
      g_.inputBuffer(i)->clean();
    }
  }

 private:
  bpurt::Graph& g_;
  const Args& a_;
  uint32_t seed_;
  std::vector<size_t> images_;
  std::vector<std::vector<std::vector<int64_t>>> conf_;
  std::vector<std::shared_ptr<bpurt::Buffer>> bufs_;
};

int soakMode(OwnEngine& e, const Args& a) {
  int bad = 0;
  for (size_t g = 0; g < a.graphs.size(); ++g) {
    fillInputs(e, (int)g, a.seed);
    e.run((int)g);
    std::vector<std::vector<uint8_t>> first;
    for (size_t i = 0; i < e.nOut((int)g); ++i) first.push_back(gather(e.out((int)g, i)));
    // A second set of output buffers: the runs alternate between the two, so that every run
    // rewrites the task descriptors, as a decode loop trading cache buffers does.
    bpurt::Graph& gr = e.graph((int)g);
    Relayout relayout(gr, a, a.seed);
    if (relayout.layouts()) relayout.apply(0);
    std::vector<std::shared_ptr<bpurt::Buffer>> sets[2];
    std::map<const bpurt::Buffer*, std::shared_ptr<bpurt::Buffer>> twin;
    for (size_t i = 0; i < gr.numOutputs(); ++i) {
      auto b = gr.outputBuffer(i);
      auto& t = twin[b.get()];
      if (!t) t = bpurt::Buffer::create(b->size());
      sets[0].push_back(b);
      sets[1].push_back(t);
    }
    auto use = [&](int k) {
      for (size_t i = 0; i < gr.numOutputs(); ++i) gr.bindOutput(i, sets[k][i]);
    };
    use(1);
    e.run((int)g);
    use(0);
    const uint64_t held0 = bpurt::allocatedBytes(), tasks0 = bpurt::detail::liveTasks();
    const DmaBufs dma0 = dmaBufs();
    int differ = 0;
    std::vector<double> ms;
    for (int r = 0; r < a.count; ++r) {
      if (relayout.layouts()) relayout.apply((size_t)r % relayout.layouts());
      use(r & 1);
      const auto t = Clock::now();
      e.run((int)g);
      ms.push_back(msSince(t));
      bool same = true;
      for (size_t i = 0; i < e.nOut((int)g) && same; ++i) same = gather(e.out((int)g, i)) == first[i];
      differ += !same;
    }
    const uint64_t held1 = bpurt::allocatedBytes(), tasks1 = bpurt::detail::liveTasks();
    const DmaBufs dma1 = dmaBufs();
    use(0);
    if (relayout.layouts()) std::printf("[soak] %s: image inputs laid out %zu ways, changed before every run\n", a.graphs[g].c_str(), relayout.layouts());
    std::printf("[soak] %s: %d runs on alternating output buffers, %d with outputs different from the first; held by the module %.1f -> %.1f MB "
                "and %llu -> %llu tasks; dma-bufs the kernel counts for this process %zu / %.1f MB -> %zu / %.1f MB\n",
                a.graphs[g].c_str(), a.count, differ, held0 / 1048576.0, held1 / 1048576.0, (unsigned long long)tasks0,
                (unsigned long long)tasks1, dma0.count, dma0.bytes / 1048576.0, dma1.count, dma1.bytes / 1048576.0);
    if (held1 != held0 || tasks1 != tasks0 || dma1.bytes != dma0.bytes || dma1.count != dma0.count) {
      std::printf("[soak]   MEMORY OR TASKS CHANGED\n");
      ++bad;
    }
    printStats("[soak]   run", ms);
    bad += differ;
  }
  return bad ? 1 : 0;
}

// A long graph loops at the low priority in one thread; the short one runs every few ms in
// this thread, at the low and then at the high priority. Priorities are libbpu levels for
// ours and UCP priorities (0..255) for libdnn.
int prioMode(const Args& a) {
  std::unique_ptr<Engine> lo, hi;
  if (a.engine == "dnn") {
    lo = std::make_unique<DnnEngine>(a.model, std::vector<std::string>{a.graphs[0]}, 0, false);
    hi = std::make_unique<DnnEngine>(a.shortModel, std::vector<std::string>{a.shortGraph}, 0, false);
  } else {
    lo = std::make_unique<OwnEngine>(a.model, std::vector<std::string>{a.graphs[0]}, a.threads);
    hi = std::make_unique<OwnEngine>(a.shortModel, std::vector<std::string>{a.shortGraph}, a.threads);
  }
  fillInputs(*lo, 0, a.seed);
  fillInputs(*hi, 0, a.seed);
  auto timed = [](Engine& e, int n) {
    std::vector<double> v;
    for (int i = 0; i < n; ++i) {
      const auto t = Clock::now();
      e.run(0);
      v.push_back(msSince(t));
    }
    return v;
  };
  timed(*lo, 1);
  timed(*hi, 1);
  const std::string tag = "[prio] " + std::string(lo->name()) + " ";
  printStats((tag + a.graphs[0] + " alone").c_str(), timed(*lo, 5));
  printStats((tag + a.shortGraph + " alone").c_str(), timed(*hi, 50));
  const int top = a.top >= 0 ? a.top : a.engine == "dnn" ? 255 : 2;
  for (int p : {0, top, 0, top}) {
    lo->setPriority(0);
    hi->setPriority(p);
    std::atomic<bool> stop{false};
    std::atomic<int> longRuns{0};
    std::string bgError;
    std::thread bg([&] {
      try {
        while (!stop) {
          lo->run(0);
          ++longRuns;
        }
      } catch (const std::exception& e) {
        bgError = e.what();
      }
    });
    std::vector<double> v;
    std::string fgError;
    const auto t0 = Clock::now();
    try {
      while (msSince(t0) < a.secs * 1000 && bgError.empty()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(7));   // land at varying points of the long graph
        const auto t = Clock::now();
        hi->run(0);
        v.push_back(msSince(t));
      }
    } catch (const std::exception& e) {
      fgError = e.what();
    }
    stop = true;
    bg.join();
    if (!bgError.empty() || !fgError.empty()) die("--prio: " + bgError + (bgError.empty() ? "" : " / ") + fgError);
    printStats((tag + a.shortGraph + " at priority " + std::to_string(p) + " beside " + a.graphs[0] + " at 0 (" +
                std::to_string(longRuns.load()) + " long runs)").c_str(),
               v);
  }
  return 0;
}

void fillGraphInputs(bpurt::Graph& g, uint32_t seed) {
  for (size_t i = 0; i < g.numInputs(); ++i) {
    fill(ownView(g.input(i), g.inputData(i), g.inputStrides(i)), seed * 1000 + (uint32_t)i + 1);
    g.inputBuffer(i)->clean();
  }
}
std::vector<std::vector<uint8_t>> graphOutputs(bpurt::Graph& g) {
  std::vector<std::vector<uint8_t>> v;
  for (size_t i = 0; i < g.numOutputs(); ++i) v.push_back(gather(ownView(g.output(i), g.outputData(i), g.output(i).strides)));
  return v;
}

// Whether a file has temporaries in the BPU's on-chip L2 memory (S600 builds compiled with
// max_l2m_size).
bool usesL2m(const std::string& path) {
  try {
    const bpurt::detail::HbmFile f(path);
    for (const auto& m : f.memspaces)
      if (m.location == bpurt::detail::kLocL2m) return true;
  } catch (const std::exception&) {
  }
  return false;
}

int failMode(const Args& a) {
  using bpurt::allocatedBytes;
  using bpurt::detail::liveTasks;
  namespace hook = bpurt::detail;
  int bad = 0;
  auto check = [&](bool ok, const std::string& what) {
    std::printf("[fail] %-66s %s\n", what.c_str(), ok ? "ok" : "FAILED");
    bad += !ok;
  };
  // Runs `f`, which must throw bpurt::Error and leave no task and no memory behind
  // beyond `kept()` bytes, what the objects that outlive the call legitimately hold now.
  auto expectError = [&](const std::string& what, auto f, std::function<uint64_t()> kept = [] { return uint64_t(0); }) {
    const uint64_t bytes = allocatedBytes(), tasks = liveTasks();
    std::string msg;
    try {
      f();
    } catch (const bpurt::Error& e) {
      msg = e.what();
    }
    hook::failMemAllocation(0);
    hook::failTaskAllocation(0);
    if (msg.size() > 100) msg = msg.substr(0, 97) + "...";
    std::printf("[fail] %s -> %s\n", what.c_str(), msg.empty() ? "(no error)" : msg.c_str());
    const uint64_t extra = kept();
    check(!msg.empty() && allocatedBytes() == bytes + extra && liveTasks() == tasks,
          extra ? "  threw; holds only the " + std::to_string(extra >> 10) + " KiB now in use" : std::string("  threw, holds what it held before"));
  };
  const std::string g0 = a.graphs[0];

  // ---- loading
  expectError("missing file", [&] { bpurt::Model::open(a.tmp + "/bpurt_compare.no-such-model.hbm"); });
  {
    const std::string cut = a.tmp + "/bpurt_compare." + std::to_string(getpid()) + ".cut.hbm";
    FILE* in = std::fopen(a.model.c_str(), "rb");
    FILE* out = std::fopen(cut.c_str(), "wb");
    if (!in || !out) die("cannot copy the model to " + cut);
    std::fseek(in, 0, SEEK_END);
    uint64_t left = (uint64_t)std::ftell(in) / 2;
    std::fseek(in, 0, SEEK_SET);
    std::vector<char> buf(1 << 20);
    while (left) {
      const size_t n = (size_t)std::min<uint64_t>(left, buf.size());
      if (std::fread(buf.data(), 1, n, in) != n) die("cannot read " + a.model);
      std::fwrite(buf.data(), 1, n, out);
      left -= n;
    }
    std::fclose(in);
    std::fclose(out);
    expectError("first half of the file", [&] { bpurt::Model::open(cut); });
    std::remove(cut.c_str());
  }
  expectError("load, memory for the model refused", [&] {
    hook::failMemAllocation(1);
    bpurt::Model::open(a.model);
  });

  auto model = bpurt::Model::open(a.model);
  check(true, "load after the failures");
  const uint64_t loaded = allocatedBytes();
  expectError("unknown graph", [&] { bpurt::Graph x(model, "no-such-graph"); });
  expectError("graph built, memory for its task descriptors refused", [&] {
    hook::failMemAllocation(1);
    bpurt::Graph x(model, g0);
  });
  if (usesL2m(a.model))   // the descriptors' memory first, then the first L2M partition
    expectError("graph built, its L2M refused", [&] {
      hook::failMemAllocation(2);
      bpurt::Graph x(model, g0);
    });

  // ---- the first run: scratch, then the output buffers, then one task per BPU node
  std::vector<std::vector<uint8_t>> want;
  {
    bpurt::Graph ref(model, g0);
    fillGraphInputs(ref, a.seed);
    ref.run();
    want = graphOutputs(ref);
  }
  {
    bpurt::GraphOptions o;
    o.scratch = bpurt::Scratch::create();   // its own, so the first run has to allocate it
    bpurt::Graph g(model, g0, o);
    fillGraphInputs(g, a.seed);
    const size_t tasks = g.info().bpu_tasks;   // one per BPU node and core
    // The inputs have their buffers already; a first run allocates the scratch, then a
    // buffer for each output, then one task per BPU node and core.
    auto outputBytes = [&] {
      std::set<const bpurt::Buffer*> seen;
      uint64_t n = 0;
      for (size_t i = 0; i < g.numOutputs(); ++i) {
        auto b = g.outputBuffer(i);
        if (seen.insert(b.get()).second) n += b->size();
      }
      return n;
    };
    expectError("first run, memory for the scratch refused", [&] {
      hook::failMemAllocation(1);
      g.run();
    });
    expectError("first run, memory for the first output refused", [&] {
      hook::failMemAllocation(2);
      g.run();
    }, [&] { return o.scratch->size(); });
    expectError("first run, the last BPU task refused (" + std::to_string(tasks - 1) + " taken before it), and the one per core after it", [&] {
      hook::failTaskAllocation((uint32_t)tasks, 1000);
      g.run();
    }, outputBytes);
    {
      // The board out of task ids for the graph's own: it keeps one per core instead.
      const uint64_t before = liveTasks();
      hook::failTaskAllocation((uint32_t)tasks, 1);
      g.run();
      hook::failTaskAllocation(0);
      const uint64_t held = liveTasks() - before;
      check(graphOutputs(g) == want && held >= 1 && held < tasks + 1,
            "the last BPU task refused: runs bit-identically on " + std::to_string(held) + " task(s), one per core, instead of " +
                std::to_string(tasks));
    }
    g.run();
    check(graphOutputs(g) == want, "the same graph run again: bit-identical");
    g.run();
    check(graphOutputs(g) == want, "and once more");
  }
  model.reset();
  // What SPU calls use stays until the process exits (src/spu.cc).
  const uint64_t kept = hook::spuKeptBytes();
  check(allocatedBytes() == kept && liveTasks() == 0,
        kept ? "everything released once the model and graphs are gone, but the " + std::to_string(kept >> 10) +
                   " KiB kept for SPU calls"
             : std::string("everything released once the model and graphs are gone"));

  // ---- leave a loaded model and a configured graph to the exit handler
  auto* m = new std::shared_ptr<bpurt::Model>(bpurt::Model::open(a.model));   // never deleted
  auto* g = new bpurt::Graph(*m, g0);                                          // never deleted
  fillGraphInputs(*g, a.seed);
  g->run();
  check(graphOutputs(*g) == want, "reloaded: bit-identical");
  check(allocatedBytes() >= loaded, "loaded again");
  std::printf("[fail] exiting with %.1f MB of BPU memory and %llu tasks still held, for the exit handler\n",
              allocatedBytes() / 1048576.0, (unsigned long long)liveTasks());
  return bad ? 1 : 0;
}

// Strides that break a rule, and buffers too small for the strides set, must be refused with
// an Error that leaves the graph as it was; it must then still run bit-identically.
int badStridesMode(const Args& a) {
  int bad = 0;
  auto check = [&](bool ok, const std::string& what) {
    std::printf("[strides] %-72s %s\n", what.c_str(), ok ? "ok" : "FAILED");
    bad += !ok;
  };
  OwnEngine e(a.model, {a.graphs[0]}, a.threads, a.layout());
  bpurt::Graph& g = e.graph(0);
  int img = -1;
  for (size_t i = 0; i < g.numInputs() && img < 0; ++i)
    if (runTimeStrides(g.input(i).strides)) img = (int)i;
  if (img < 0) die(a.graphs[0] + " has no image input");
  const auto& t = g.input((size_t)img);
  const std::vector<int64_t> good = g.inputStrides((size_t)img);
  fillGraphInputs(g, a.seed);
  g.run();
  const auto want = graphOutputs(g);
  std::printf("[strides] %s: input %s %s\n", a.graphs[0].c_str(), t.name.c_str(), stridesText(good).c_str());

  auto refused = [&](const std::string& what, std::function<void()> f) {
    std::string msg;
    try {
      f();
    } catch (const bpurt::Error& x) {
      msg = x.what();
    }
    std::printf("[strides] %s -> %s\n", what.c_str(), msg.empty() ? "(no error)" : msg.c_str());
    check(!msg.empty() && g.inputStrides((size_t)img) == good, "  refused, strides unchanged");
  };
  const int64_t rowBytes = t.dims[2] * good[2];
  const int64_t al = (int64_t)t.alignment;   // 32 bytes in S100 / S100P files, 64 in S600 ones
  auto with = [&](int64_t row, int64_t batch) {
    std::vector<int64_t> s = good;
    s[1] = row;
    s[0] = batch ? batch : t.dims[1] * row;
    return s;
  };
  refused("row stride not a multiple of the alignment", [&] { g.setInputStrides((size_t)img, with(good[1] + al / 2, 0)); });
  refused("row stride shorter than a row", [&] { g.setInputStrides((size_t)img, with((rowBytes - 1) / al * al, 0)); });
  refused("batch stride short of rows x row stride", [&] { g.setInputStrides((size_t)img, with(good[1] + al, t.dims[1] * good[1])); });
  refused("batch stride not a multiple of the alignment", [&] { g.setInputStrides((size_t)img, with(good[1], good[0] + al / 2)); });
  refused("row stride above 4 MiB", [&] { g.setInputStrides((size_t)img, with((4 << 20) + al, 0)); });
  refused("a fixed stride changed", [&] {
    auto s = good;
    s[2] += 1;
    g.setInputStrides((size_t)img, s);
  });
  refused("three strides for four dimensions", [&] {
    auto s = good;
    s.pop_back();
    g.setInputStrides((size_t)img, s);
  });
  refused("a buffer too small for the strides in force", [&] {
    g.bindInput((size_t)img, bpurt::Buffer::create((uint64_t)(good[0] * t.dims[0]) / 2));   // sizes go up to pages
  });
  refused("an offset off the alignment", [&] {
    g.bindInput((size_t)img, bpurt::Buffer::create((uint64_t)(good[0] * t.dims[0]) + 4096), (uint64_t)al / 2);
  });
  for (size_t i = 0; i < g.numInputs(); ++i)
    if (!runTimeStrides(g.input(i).strides)) {
      refused("strides for an input whose strides are fixed", [&] {
        auto s = g.input(i).strides;
        s[0] += 32;
        g.setInputStrides(i, s);
      });
      break;
    }

  // Wider strides, the buffer bound before them too small: run() refuses, nothing changes.
  const auto wide = with(good[1] + 1024, 0);
  g.setInputStrides((size_t)img, wide);
  check(g.inputStrides((size_t)img) == wide, "wider strides accepted");
  std::string msg;
  try {
    g.run();
  } catch (const bpurt::Error& x) {
    msg = x.what();
  }
  std::printf("[strides] run with the old buffer -> %s\n", msg.empty() ? "(no error)" : msg.c_str());
  check(!msg.empty(), "  refused");
  g.bindInput((size_t)img, bpurt::Buffer::create((uint64_t)(wide[0] * t.dims[0])));
  fillGraphInputs(g, a.seed);
  g.run();
  check(graphOutputs(g) == want, "a buffer that size bound: bit-identical");
  g.setInputStrides((size_t)img, good);
  fillGraphInputs(g, a.seed);
  g.run();
  check(graphOutputs(g) == want, "back to the first strides, same buffer: bit-identical");
  return bad ? 1 : 0;
}

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  size_t p = 0;
  while (p <= s.size()) {
    size_t q = s.find(',', p);
    if (q == std::string::npos) q = s.size();
    out.push_back(s.substr(p, q - p));
    p = q + 1;
  }
  return out;
}

Args parse(int argc, char** argv) {
  if (argc < 3) die("usage: bpurt_compare <model.hbm> <graph>[,<graph>] [mode] [options] (see the source)");
  Args a;
  a.model = argv[1];
  a.graphs = split(argv[2]);
  const char* t = std::getenv("TMPDIR");
  a.tmp = t && *t ? t : "/tmp";
  for (int i = 3; i < argc; ++i) {
    const std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) die(s + " needs a value");
      return argv[++i];
    };
    if (s == "--check") a.mode = "check";
    else if (s == "--pingpong") { a.mode = "pingpong"; a.count = std::stoi(next()); }
    else if (s == "--chain") a.mode = "chain";
    else if (s == "--time") { a.mode = "time"; a.count = std::stoi(next()); }
    else if (s == "--soak") { a.mode = "soak"; a.count = std::stoi(next()); }
    else if (s == "--prio") { a.mode = "prio"; a.shortModel = next(); a.shortGraph = next(); }
    else if (s == "--info") a.mode = "info";
    else if (s == "--desc") a.mode = "desc";
    else if (s == "--leak") a.mode = "leak";
    else if (s == "--fail") a.mode = "fail";
    else if (s == "--fits") { a.mode = "fits"; a.count = std::stoi(next()); }
    else if (s == "--secs") a.secs = std::stod(next());
    else if (s == "--top") a.top = std::stoi(next());
    else if (s == "--engine") a.engine = next();
    else if (s == "--separate") a.separate = true;
    else if (s == "--core") gCore = (uint32_t)std::atoi(next().c_str());
    else if (s == "--wrap") gWrap = true;
    else if (s == "--wrap-plain") gWrap = gWrapPlain = true;
    else if (s == "--async") gAsync = true;
    else if (s == "--plugin") a.plugin = next();
    else if (s == "--threads") a.threads = std::stoi(next());
    else if (s == "--seed") a.seed = (uint32_t)std::stoul(next());
    else if (s == "--tmp") a.tmp = next();
    else if (s == "--hold") a.hold = true;
    else if (s == "--dnn-prio") a.dnnPrio = std::stoi(next());
    else if (s == "--child-ref") { a.child = true; a.ref = next(); }
    else if (s == "--one-block-max") gLoad.one_block_max = std::stoull(next()) << 20;
    else if (s == "--image-check") bpurt::detail::setImageCheck(true);
    else if (s == "--strides") a.strides.push_back(next());
    else if (s == "--one-buffer") a.oneBuffer = true;
    else if (s == "--bad-strides") a.mode = "bad-strides";
    else if (s == "--wrap-regions") {
      a.mode = "wrap-regions";
      if (i + 1 < argc && argv[i + 1][0] != '-') a.wrapMiB = std::stoull(argv[++i]);
    }
    else die("unknown option " + s);
  }
  return a;
}

// --wrap-regions: see the usage at the top.
int wrapRegionsMode(const Args& a) {
  const uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
  const bpurt::BpuMemory m = bpurt::bpuMemory();
  if (!m.spans_regions) die("--wrap-regions: on this board one allocation cannot span ION regions");
  if (!m.complete) die("--wrap-regions: run as root, so that every process's BPU memory is counted");
  if (!m.users.empty()) die("--wrap-regions: other processes hold BPU memory; the board must be idle");
  const uint64_t size = a.wrapMiB ? a.wrapMiB * MiB : (m.largest_region + 64 * MiB + MiB - 1) / MiB * MiB;
  if (size <= m.largest_region) die("--wrap-regions: the buffer must be larger than the largest region");
  auto model = bpurt::Model::open(a.model, gLoad);
  bpurt::Graph ref(model, a.graphs[0]);
  const bpurt::GraphInfo& gi = ref.info();
  for (const auto& t : gi.inputs)
    if (runTimeStrides(t.strides)) die("--wrap-regions: graph " + a.graphs[0] + " has an image input; take another");
  if (size + model->imageBytes() + GiB > m.free) die("--wrap-regions: not enough free BPU memory");
  fillGraphInputs(ref, a.seed);
  ref.run();
  const auto want = graphOutputs(ref);
  uint64_t total = 0;
  auto room = [](uint64_t off, const bpurt::TensorInfo& t) {
    const uint64_t al = std::max<uint64_t>(4096, t.alignment);
    return (off + al - 1) / al * al;
  };
  for (const auto& t : gi.inputs) total = room(total, t) + t.buffer_size;
  for (const auto& t : gi.outputs) total = room(total, t) + t.buffer_size;
  std::printf("[wrap] largest region %llu MiB; one buffer of %llu MiB, %llu MiB of it for the graph's tensors\n",
              (unsigned long long)(m.largest_region / MiB), (unsigned long long)(size / MiB), (unsigned long long)(total / MiB + 1));
  auto big = wrapUcp(size);
  std::printf("[wrap] mapped: device 0x%llx\n", (unsigned long long)big->deviceAddress());
  bool ok = true;
  for (uint64_t start : {uint64_t(0), (size - total) / 2 / GiB * GiB + GiB / 2, (size - total) / 4096 * 4096 - 4096}) {
    {
      bpurt::Graph g(model, a.graphs[0]);
      uint64_t off = start;
      for (size_t i = 0; i < gi.inputs.size(); ++i) {
        off = room(off, gi.inputs[i]);
        std::memcpy(static_cast<uint8_t*>(big->data()) + off, ref.inputData(i), gi.inputs[i].buffer_size);
        big->clean(off, gi.inputs[i].buffer_size);
        g.bindInput(i, big, off);
        off += gi.inputs[i].buffer_size;
      }
      for (size_t i = 0; i < gi.outputs.size(); ++i) {
        off = room(off, gi.outputs[i]);
        g.bindOutput(i, big, off);
        off += gi.outputs[i].buffer_size;
      }
      g.run();
      const bool same = graphOutputs(g) == want;
      ok = ok && same;
      std::printf("[wrap] tensors from %.1f MiB in: %s\n", start / (double)MiB, same ? "bit-identical" : "DIFFERENT");
    }
  }
  big.reset();   // the graphs are gone: this frees the buffer (hbUCPFree)
  std::printf("[wrap] %s; now read the kernel log for 'Failed to unmap' and oops lines\n", ok ? "all bit-identical" : "DIFFERENCES FOUND");
  return ok ? 0 : 1;
}

int infoMode(const Args& a) {
  for (const auto& g : bpurt::Model::describe(a.model)) {
    std::printf("graph %s: %zu inputs, %zu outputs, %zu BPU nodes (%zu tasks, %zu cores), %zu CPU nodes, temporary %.1f MB, "
                "intermediate %.1f MB\n",
                g.name.c_str(), g.inputs.size(), g.outputs.size(), g.bpu_nodes, g.bpu_tasks, g.cores, g.cpu_nodes,
                g.temporary_bytes / 1048576.0, g.intermediate_bytes / 1048576.0);
    for (const auto& op : g.cpu_ops) std::printf("  CPU operator %s\n", op.c_str());
    for (const auto& u : g.unsupported) std::printf("  UNSUPPORTED: %s\n", u.c_str());
    for (const auto* list : {&g.inputs, &g.outputs})
      for (const auto& t : *list) {
        std::string d, s;
        for (auto x : t.dims) d += std::to_string(x) + ",";
        for (auto x : t.strides) s += std::to_string(x) + ",";
        // A non-zero offset means the tensor shares its memory space (and so its binding) with another.
        std::string q;
        if (!t.scales.empty()) {
          char b[64];
          std::snprintf(b, sizeof b, " scale %.9g", t.scales[0]);
          q = b;
          if (t.scales.size() > 1) q += " (" + std::to_string(t.scales.size()) + " along axis " + std::to_string(t.quant_axis) + ")";
          if (!t.zero_points.empty() && t.zero_points[0] != 0) q += " zero point " + std::to_string(t.zero_points[0]);
        }
        std::printf("  %-6s %-24s %-5s [%s] strides [%s] buffer %llu%s%s\n", list == &g.inputs ? "input" : "output",
                    t.name.c_str(), bpurt::dtypeName(t.dtype), d.c_str(), s.c_str(), (unsigned long long)t.buffer_size,
                    t.offset ? (" at offset " + std::to_string(t.offset)).c_str() : "", q.c_str());
      }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  Args a = parse(argc, argv);
  if (!a.plugin.empty()) setenv("HB_NN_CUSTOM_LIB_PATH", a.plugin.c_str(), 1);
  if (a.mode != "info" && usesL2m(a.model)) {
    // libdnn runs such a file only with its L2M sizes given, before it starts (as the S600's
    // four cores split the 24 MiB; BLLM sets the same). It then holds the L2M until its
    // process ends, so ours can only get it once libdnn is gone: libdnn in a child.
    setenv("HB_DNN_USER_DEFINED_L2M_SIZES", "6:6:6:6", 0);
    if (a.engine == "both" && !a.child && !a.separate) {
      a.separate = true;
      std::printf("%s uses L2M: libdnn runs in a child process (--separate)\n", a.model.c_str());
    }
  }
  try {
    if (a.mode == "info") return infoMode(a);
    if (a.mode == "desc") {
      // The file's own description against hbDNNGetHBMDesc (libdnn loads the file for it).
      const std::string ours = bpurt::Model::fileDescription(a.model);
      const char* files[] = {a.model.c_str()};
      hbDNNPackedHandle_t h = nullptr;
      if (hbDNNInitializeFromFiles(&h, files, 1) != 0) die("libdnn cannot load " + a.model);
      const char* d = nullptr;
      uint32_t n = 0;
      int32_t type = 0;
      const int32_t rc = hbDNNGetHBMDesc(&d, &n, &type, h, 0);
      std::string theirs = rc == 0 && d ? std::string(d, n) : std::string();
      while (!theirs.empty() && theirs.back() == '\0') theirs.pop_back();
      hbDNNRelease(h);
      const bool same = rc == 0 && ours == theirs;
      std::printf("[desc] %s: ours %zu bytes, libdnn %zu bytes (rc %d): %s\n", a.model.c_str(), ours.size(), theirs.size(), rc,
                  same ? "identical" : "DIFFERS");
      return same ? 0 : 1;
    }
    if (a.mode == "prio") return prioMode(a);
    if (a.mode == "fail") return failMode(a);
    if (a.mode == "bad-strides") return badStridesMode(a);
    if (a.mode == "wrap-regions") return wrapRegionsMode(a);
    if (a.mode == "fits") {
      // What a load asks for, block by block (see bpurt::LoadOptions).
      const bpurt::detail::HbmFile f(a.model);
      std::vector<uint64_t> one;
      for (const auto& p : bpurt::detail::imageLayout(f, gLoad)) one.push_back(bpurt::detail::imageBlockBytes(p.second));
      std::vector<uint64_t> blocks;
      for (int i = 0; i < a.count; ++i) blocks.insert(blocks.end(), one.begin(), one.end());
      blocks.push_back(1ull << 30);
      const bool ok = fitsAll(blocks);
      std::string what;
      for (uint64_t b : one) what += (what.empty() ? "" : " + ") + std::to_string(b >> 20) + " MiB";
      std::printf("[fits] %s: %d x (%s) + 1024 MiB: %s\n", a.model.c_str(), a.count,
                  what.c_str(), ok ? "fits" : "DOES NOT FIT");
      return ok ? 0 : 3;
    }
    if (a.mode == "time") {
      if (a.engine == "own") {
        OwnEngine e(a.model, a.graphs, a.threads, a.layout());
        return timeMode(e, a);
      }
      if (a.engine == "dnn") {
        DnnEngine e(a.model, a.graphs, a.dnnPrio, a.hold, a.layout());
        return timeMode(e, a);
      }
      die("--time needs --engine own or --engine dnn");
    }
    if (a.mode == "leak") {
      auto* e = new OwnEngine(a.model, a.graphs, a.threads, a.layout());   // never deleted, on purpose
      for (size_t g = 0; g < a.graphs.size(); ++g) {
        fillInputs(*e, (int)g, a.seed);
        e->run((int)g);
      }
      std::printf("[leak] exiting with %.1f MB of BPU memory still held\n", bpurt::allocatedBytes() / 1048576.0);
      return 0;
    }
    if (a.mode == "soak") {
      OwnEngine e(a.model, a.graphs, a.threads, a.layout());
      return soakMode(e, a);
    }
    // comparisons
    if (a.child) {   // the libdnn half of --separate
      DnnEngine d(a.model, a.graphs, a.dnnPrio, a.hold, a.layout());
      int bad = compareProps(d, a);
      Recorder rec(a.ref, true);
      scenario(d, a, rec);
      return bad ? 1 : 0;
    }
    const std::string ref = a.tmp + "/bpurt_compare." + std::to_string(getpid()) + ".ref";
    int bad = 0;
    if (a.separate || a.engine == "own") {
      if (a.engine == "own") die("comparisons need libdnn: use --engine both or --separate");
      const pid_t pid = fork();
      if (pid < 0) die("fork failed");
      if (pid == 0) {
        std::vector<std::string> args(argv, argv + argc);
        args.push_back("--child-ref");
        args.push_back(ref);
        std::vector<char*> cargs;
        for (auto& s : args) cargs.push_back(s.data());
        cargs.push_back(nullptr);
        execv("/proc/self/exe", cargs.data());
        _exit(127);
      }
      int status = 0;
      waitpid(pid, &status, 0);
      if (!WIFEXITED(status) || WEXITSTATUS(status) > 1) die("the libdnn child failed");
      bad += WEXITSTATUS(status);
      OwnEngine o(a.model, a.graphs, a.threads, a.layout());
      Recorder rec(ref, false);
      scenario(o, a, rec);
      bad += rec.bad();
    } else {
      // Both in one process: libdnn first (it creates the process's libhbrt4 instance),
      // then ours, then libdnn again to show it is unaffected.
      DnnEngine d(a.model, a.graphs, a.dnnPrio, a.hold, a.layout());
      bad += compareProps(d, a);
      {
        Recorder rec(ref, true);
        scenario(d, a, rec);
      }
      OwnEngine o(a.model, a.graphs, a.threads, a.layout());
      {
        Recorder rec(ref, false);
        scenario(o, a, rec);
        bad += rec.bad();
      }
      if (a.mode == "check") {   // with ours still loaded
        std::printf("[dnn] running again with ours loaded\n");
        Recorder rec(ref, false);
        scenario(d, a, rec);
        bad += rec.bad();
      }
    }
    std::remove(ref.c_str());
    std::printf("[result] %s\n", bad ? "DIFFERENCES FOUND" : "all bit-identical");
    return bad ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bpurt_compare: %s\n", e.what());
    return 2;
  }
}
