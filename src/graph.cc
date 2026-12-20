// Graph: task descriptors, buffer bindings and the run loop.
#include <sched.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "cpu/matmul.h"
#include "cpu/worker_pool.h"
#include "cpu_kernels.h"
#include "descriptor.h"
#include "internal.h"
#include "tracing.h"

namespace bpurt {

using namespace detail;

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

uint64_t monotonicNs() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

int threadsFor(int requested) {
  if (requested > 0) return std::min(requested, 16);
  if (const char* e = std::getenv("BPURT_CPU_THREADS")) {
    const int v = std::atoi(e);
    if (v >= 1) return std::min(v, 16);
  }
  cpu_set_t set;
  CPU_ZERO(&set);
  const int cores = sched_getaffinity(0, sizeof set, &set) == 0 ? CPU_COUNT(&set) : 1;
  return cores < 3 ? 1 : cores < 12 ? 2 : 4;
}

// One pool per thread count, alive until the process exits (its workers are detached).
cpu::WorkerPool* poolFor(int threads) {
  static std::mutex mu;
  static std::map<int, cpu::WorkerPool*> pools;
  std::lock_guard<std::mutex> l(mu);
  auto& p = pools[threads];
  if (!p) p = new cpu::WorkerPool(threads);
  return p;
}

// The first word of the descriptor's feature list, per target: what every descriptor the
// vendor runtime built on an S100P carried, for nash-m and nash-e files alike, and for
// nash-p on an S600. Other targets are refused upstream.
std::array<uint32_t, 6> featuresFor(const std::string& march) {
  std::array<uint32_t, 6> f{};
  f[0] = march == "nash-p" ? 0x16 : 0xe;
  return f;
}

// Below this many multiply-adds in a region, handing batches to a second core does not pay.
// The pool's workers spin between regions, so the bar is low: on the 0.8B prefill, splitting
// the [16, 16, 16] products as well (65536 multiply-adds) saved about 1 ms of 27 per chunk
// over leaving everything below 400000 on one core.
constexpr uint64_t kParallelWork = 32768;

}  // namespace

struct Graph::Impl {
  std::shared_ptr<Model> model;
  Model::Impl* m = nullptr;
  std::shared_ptr<const Plan> plan;
  std::shared_ptr<Scratch> scratch;
  GraphOptions opt;
  cpu::WorkerPool* pool = nullptr;
  int threads = 1;

  struct SlotState {
    std::shared_ptr<Buffer> buf;   // inputs and outputs
    uint64_t off = 0;
    uint64_t size = 0;             // bytes the binding must hold (image planes: at the strides in force)
    uint64_t va = 0;
    uint64_t bpuVa = 0;   // what the descriptor carries (libbpu's address; va unless registered)
    uint64_t dev[kMaxCores] = {0, 0, 0, 0}, host[kMaxCores] = {0, 0, 0, 0};   // per core
    bool dirty = true;
    std::vector<std::pair<uint32_t, uint32_t>> uses;   // (descriptor, memory entry)
    void place(const DevMem& m, uint64_t o) {
      va = m.va + o;
      bpuVa = m.bpuVa + o;
      for (uint32_t c = 0; c < kMaxCores; ++c) {
        dev[c] = m.coreDev[c] + o;
        host[c] = m.coreHost[c] + o;
      }
      dirty = true;
    }
  };
  std::vector<SlotState> slots;

  struct Desc {
    std::vector<uint8_t> bytes;
    std::vector<MemFieldPos> pos;
    uint64_t slabOff = 0;
    uint64_t task = 0;
    uint32_t node = 0;
    uint32_t core = 0;
    bool bound = false;   // its task is bound to `core` (see configure())
  };
  std::vector<Desc> descs;          // per BPU node, one per core it runs on, cores in order
  std::vector<uint32_t> nodeDesc;   // per BPU node: its first descriptor
  DevMem slab;   // every descriptor of this graph, each on its own page

  // One task per core (bound or not) instead of one per descriptor, pointed at each node's
  // descriptor as the node is submitted: see configure().
  bool ring = false;
  std::vector<uint64_t> ringTasks;
  static size_t ringKey(const Desc& d) { return (size_t)d.core * 2 + (d.bound ? 1 : 0); }
  uint64_t taskOf(const Desc& d) const { return ring ? ringTasks[ringKey(d)] : d.task; }
  void loadTask(const Desc& d) {
    const uint64_t t = ringTasks[ringKey(d)];
    taskConfigure(t, slab.va + d.slabOff, (uint32_t)d.bytes.size());
    taskSetPriority(t, appliedPrio);
    if (d.bound) taskBindCore(t, d.core);
  }
  void freeTasks() {
    for (auto& d : descs) {
      taskFree(d.task);   // cancels a task still queued
      d.task = 0;
    }
    for (auto& t : ringTasks) {
      taskFree(t);
      t = 0;
    }
  }

  struct RegionRun {
    const Region* r = nullptr;
    bool stockMatMul = true;   // GraphOptions::matmul
    std::vector<std::array<uint8_t*, 3>> ptrs;   // per op: out, a, b
    std::vector<std::unique_ptr<CpuKernel>> kernels;   // per Region::kernels entry
    std::vector<std::vector<uint8_t*>> operands;       // and the addresses of its tensors
  };
  std::vector<RegionRun> regions;

  // Image planes (Plan::images): the strides in force, and the stride registers they set.
  std::vector<std::vector<int64_t>> imageStrides;
  struct StrideReg {
    uint32_t desc = 0, pos = 0, image = 0, dim = 0;
  };
  std::vector<StrideReg> strideRegs;
  bool stridesDirty = false;

  uint64_t scratchVersion = UINT64_MAX;
  bool ioDirty = true, configured = false, broken = false;
  uint32_t prio = 0, appliedPrio = 0;
  RunStats stats;

  // A run between submit() and wait(): the scratch's gate is held, and step `queued` (a BPU
  // segment) may already be on the BPU.
  bool inFlight = false;
  size_t queued = SIZE_MAX;
  RunOptions pendingOptions;
  Clock::time_point runStart, queuedAt;
  bool turnHeld = false;   // the queued step is a multi-core node: see multiCoreTurn()
  uint32_t l2mParts = 0;   // L2M arena partitions this graph holds (its runs take the arena's turn)

  // GraphOptions::core == kAnyCore on a board with several cores: every one-core node has a
  // descriptor (and task) per core, and each run picks the core (see pickCore()).
  bool anyCore = false;
  uint32_t variants = 1;      // descriptors per one-core node
  uint32_t runCore = 0;       // the core this run's one-core nodes go to
  bool loadHeld = false;      // this run is counted in coreLoad()[runCore]
  // The descriptor of BPU node k for its j-th core (one-core nodes: the run's core).
  uint32_t descOf(uint32_t k, uint32_t j) const {
    return nodeDesc[k] + (plan->bpuCores[k] == 1 && anyCore ? runCore : j);
  }
  void pickCore();
  void dropLoad();

  ~Impl() {
    dropLoad();
    freeTasks();
    devFree(slab);
    releaseTurn();
    if (inFlight) {
      if (l2mParts) l2mArena().run.unlock();
      Access::of(*scratch).run.unlock();
    }
    if (l2mParts) l2mArena().release(l2mParts);
  }

  const HbmFile& file() const { return *m->file; }

  void build();
  void ensureBuffer(int32_t slot);
  void refresh();
  void configure();
  uint8_t* addr(const TensorRef& t) const {
    return t.slot < 0 ? m->cpu(file().rodataFileOffset + t.off) : reinterpret_cast<uint8_t*>(slots[t.slot].va + t.off);
  }
  void runRegion(RegionRun& rr);
  static void job(void* arg, uint32_t b);
  // Cache maintenance on part of a slot: through its Buffer when it has one (external memory
  // is kept coherent by its owner), else on the scratch directly.
  void syncForCpu(int32_t slot, uint64_t off, uint64_t len) const {
    const SlotState& s = slots[slot];
    if (s.buf) s.buf->invalidate(s.off + off, len);
    else devInvalidate(s.va + off, len);
  }
  void syncForDevice(int32_t slot, uint64_t off, uint64_t len) const {
    const SlotState& s = slots[slot];
    if (s.buf) s.buf->clean(s.off + off, len);
    else devClean(s.va + off, len);
  }
  void submitStep(size_t i);
  void waitStep(size_t i);
  void releaseTurn();
  void finishRun();
  void traceStep(size_t i, Clock::time_point start, Clock::time_point end) const;
};

namespace {
// The multi-core nodes of this process in flight, from their submission until all their
// tasks are done. Two of them overlapping at different priorities can wait for each other
// forever: a high-priority node that arrives while some cores have started a low-priority one
// and others have not takes the cores that have not, and each waits for a peer the other
// holds (seen on the S600: both time out). At one priority that cannot happen: each node's
// tasks are handed to all its cores without another node's in between (CoreLock), and every
// core takes them in that order (on the S600, about 850 interleavings at one priority, none
// stuck). So nodes at one priority overlap, and a node at another waits until none is in
// flight; first come, first served across priorities. Single-core nodes do not take part.
// wait() may come from another thread than submit().
class MultiCoreTurn {
 public:
  void enter(uint32_t prio) {
    std::unique_lock<std::mutex> l(m_);
    const uint64_t me = next_++;
    waiting_.push_back({me, prio});
    cv_.wait(l, [&] {
      if (inFlight_ && prio_ != prio) return false;
      for (const auto& w : waiting_)
        if (w.first < me && w.second != prio) return false;   // someone at another priority came first
      return true;
    });
    for (auto it = waiting_.begin(); it != waiting_.end(); ++it)
      if (it->first == me) {
        waiting_.erase(it);
        break;
      }
    prio_ = prio;
    ++inFlight_;
    cv_.notify_all();   // those behind at this priority may follow
  }
  void leave() {
    {
      std::lock_guard<std::mutex> l(m_);
      --inFlight_;
    }
    cv_.notify_all();
  }

 private:
  std::mutex m_;
  std::condition_variable cv_;
  std::vector<std::pair<uint64_t, uint32_t>> waiting_;   // (arrival, priority)
  uint64_t next_ = 0;
  uint32_t inFlight_ = 0, prio_ = 0;
};
MultiCoreTurn& multiCoreTurn() {
  static MultiCoreTurn* t = new MultiCoreTurn;   // never destroyed: graphs released at exit may still need it
  return *t;
}

// Runs of kAnyCore graphs in flight in this process, per core.
std::atomic<int>* coreLoad() {
  static std::atomic<int>* l = new std::atomic<int>[kMaxCores]();   // never destroyed, as above
  return l;
}
}  // namespace

L2mArena& detail::l2mArena() {
  static L2mArena* a = new L2mArena;   // never destroyed, as above
  return *a;
}

void detail::L2mArena::acquire(uint32_t n) {
  if (n > kL2mParts) throw Error("L2M: " + std::to_string(n) + " partitions asked for; there are " + std::to_string(kL2mParts));
  std::lock_guard<std::mutex> l(mu);
  std::vector<uint32_t> made;
  try {
    for (uint32_t k = 0; k < n; ++k)
      if (!parts[k].va) {
        const std::string label = "bpurt_l2m_core" + std::to_string(k);
        parts[k] = devAllocL2m(kL2mPartBytes, label.c_str());
        made.push_back(k);
      }
  } catch (...) {
    for (uint32_t k : made) devFree(parts[k]);
    throw;
  }
  for (uint32_t k = 0; k < n; ++k) ++users[k];
}

void detail::L2mArena::release(uint32_t n) {
  std::lock_guard<std::mutex> l(mu);
  for (uint32_t k = 0; k < n && k < kL2mParts; ++k)
    if (users[k] && --users[k] == 0) devFree(parts[k]);
}

// ---------------------------------------------------------------- build

DescriptorSpec detail::nodeDescriptorSpec(const HbmFile& f, const Plan& plan, size_t k, uint32_t core,
                                          const ImageMap& image, const std::vector<uint64_t>& coreBase,
                                          std::vector<std::pair<int32_t, uint32_t>>* uses,
                                          std::vector<StrideRegUse>* strideRegs, const MemEntry* spuCode,
                                          SpuParts* spu) {
  const Node& n = f.nodes[plan.bpuNodes[k]];
  const MemEntry ro = image.at(f.rodataFileOffset, f.rodataSize, core);
  // A node compiled for one core has functions for core 0 only; it runs on any core with
  // that core's addresses and index, as the vendor runtime places it (captured on the S600).
  const uint32_t fnCore = plan.bpuCores[k] == 1 ? 0 : core;
  DescriptorSpec s;
  s.name = n.name;
  s.estTimeNs = n.latencyNs;
  s.objId = 0x1000 + k;   // only for the firmware's bookkeeping
  s.features = featuresFor(f.marchName);
  s.coreIndex = core;
  for (const BpuTask& t : n.tasks) {
    if (t.core != fnCore) continue;   // another core's functions
    FuncCallSpec fc;
    fc.attr = t.attrPresent;
    fc.attrValue = t.attr;
    fc.instrMem = (uint32_t)s.mems.size();
    s.mems.push_back(image.at(t.instrFileOffset, t.instrSize, core));
    for (const RegDemand& r : t.regs) {
      GprSpec g;
      g.reg = (uint16_t)r.reg;
      if (r.kind == kRegMemspace) {
        g.memory = true;
        g.value = r.offset;   // passed on as the file has it
        if (f.memspaces[r.memspace].kind == kMsConstant) {
          s.mems.push_back(ro);
        } else {
          const int32_t slot = plan.slotOf[r.memspace];
          uses->push_back({slot, (uint32_t)s.mems.size()});
          s.mems.push_back({0, plan.slots[slot].size, 0, 0});   // the caller fills these in
        }
        g.index = (uint32_t)s.mems.size() - 1;
      } else if (r.kind == kRegConstant) {
        g.value = r.value;
      } else if (r.kind == kRegCoreBase) {
        if (r.core >= coreBase.size()) throw Error("node " + n.name + ": no address for its peer on core " + std::to_string(r.core));
        g.value = coreBase[r.core];
        fc.coreBaseRegs.push_back(g.reg);
      } else if (r.kind == kRegTensorStride) {
        const std::string why = checkStrideDemand(f, plan, r);
        if (!why.empty()) throw Error("node " + n.name + ": " + why);
        StrideRegUse u = strideTarget(plan, r);
        g.value = strideRegister(plan.images[u.image].tightest[u.dim]);
        u.funccall = (uint32_t)s.funccalls.size();
        u.gpr = (uint32_t)fc.gprs.size();
        if (strideRegs) strideRegs->push_back(u);
      } else {
        throw Error("node " + n.name + ": register kind " + std::to_string(r.kind) + " cannot be built");
      }
      fc.gprs.push_back(g);
    }
    s.funccalls.push_back(std::move(fc));
  }
  if (!n.spuCalls.empty()) {
    const std::string why = checkSpuCalls(f, n);
    if (!why.empty()) throw Error(why);
    if (!spuCode || !spu) throw Error("node " + n.name + " calls SPU code; no copy of it was given");
    addSpuEntries(f, n, fnCore, *spuCode, &s, spu);
  }
  return s;
}

void Graph::Impl::build() {
  const HbmFile& f = file();
  slots.resize(plan->slots.size());
  for (size_t i = 0; i < slots.size(); ++i) slots[i].size = plan->slots[i].size;
  for (const auto& im : plan->images) imageStrides.push_back(im.tightest);
  const uint32_t pid = (uint32_t)getpid();
  const uint64_t now = monotonicNs();
  const uint32_t boardCores = std::min(coreCount(), kMaxCores);
  anyCore = opt.core == kAnyCore && boardCores > 1;
  variants = anyCore ? boardCores : 1;
  const uint32_t fixedCore = opt.core == kAnyCore ? 0 : opt.core;
  // The SPU tables carry a time stamp too: one for the whole process, so that the same node
  // gets the same tables every time (see spuTablesCopy).
  static const uint64_t spuTimeS = (uint64_t)::time(nullptr);
  uint64_t slabBytes = 0;
  for (size_t k = 0; k < plan->bpuNodes.size(); ++k) {
    nodeDesc.push_back((uint32_t)descs.size());
    const uint32_t count = plan->bpuCores[k] == 1 ? variants : plan->bpuCores[k];
    for (uint32_t i = 0; i < count; ++i) {
      // one-core nodes: where they were asked to run, or (kAnyCore) one descriptor per core
      const uint32_t c = plan->bpuCores[k] == 1 ? (anyCore ? i : fixedCore) : i;
      std::vector<std::pair<int32_t, uint32_t>> uses;
      std::vector<StrideRegUse> sr;
      SpuParts sp;
      sp.spec.pid = pid;
      sp.spec.timeS = spuTimeS;
      const MemEntry code = m->spuCode ? spuCodeEntry(*m->spuCode, c) : MemEntry{};
      DescriptorSpec s = nodeDescriptorSpec(f, *plan, k, c, m->image, m->coreBase, &uses, &sr,
                                            m->spuCode ? &code : nullptr, &sp);
      s.pid = pid;
      s.timeNs = now;
      Descriptor d = buildDescriptor(s);
      if (!sp.table.empty()) {   // the SPU tables: the process's copy of them (spu.cc)
        const DevMem& t = spuTablesCopy(sp.vars, sp.table);
        patchMemEntry(d.bytes.data(), d.pos[sp.varsMem], t.va, t.coreDev[c], t.coreHost[c]);
        patchMemEntry(d.bytes.data(), d.pos[sp.tableMem], t.va + kPage, t.coreDev[c] + kPage, t.coreHost[c] + kPage);
      }
      Desc rec;
      rec.bytes = std::move(d.bytes);
      rec.pos = std::move(d.pos);
      rec.node = plan->bpuNodes[k];
      rec.core = c;
      // The tasks of a multi-core node wait for each other inside the BPU: each must be on
      // its own core before any of them runs. So are one-core nodes with a descriptor per
      // core (kAnyCore), and those placed on another core than 0, as the vendor runtime does.
      rec.bound = plan->bpuCores[k] > 1 || anyCore || fixedCore != 0;
      rec.slabOff = slabBytes;
      slabBytes += alignUp(rec.bytes.size(), kPage);
      for (const auto& u : uses) slots[u.first].uses.push_back({(uint32_t)descs.size(), u.second});
      for (const auto& u : sr) {
        const uint32_t pos = d.constPos[u.funccall][u.gpr];
        if (!pos) throw Error("node " + f.nodes[rec.node].name + ": stride register without a value");
        strideRegs.push_back({(uint32_t)descs.size(), pos, u.image, u.dim});
      }
      descs.push_back(std::move(rec));
    }
  }
  // Descriptors are read by libbpu and the BPU firmware straight from this memory.
  slab = devAlloc(slabBytes, kMemCacheable, "bpurt_tasks");
  for (const auto& d : descs) std::memcpy(reinterpret_cast<uint8_t*>(slab.va + d.slabOff), d.bytes.data(), d.bytes.size());
  devClean(slab.va, slab.size);
  for (const auto& r : plan->regions) {
    RegionRun rr;
    rr.r = &r;
    rr.stockMatMul = opt.matmul == MatMulKernel::Stock;
    rr.ptrs.resize(r.ops.size());
    for (const KernelNode& k : r.kernels) {
      std::string why;
      auto kernel = makeCpuKernel(k.op, k.operands, &why);
      if (!kernel) throw Error("node " + f.nodes[k.node].name + ": " + why);
      // Derived from the model's constants once (e.g. scatter targets from constant indices).
      std::vector<const uint8_t*> constants(k.where.size(), nullptr);
      for (size_t i = 0; i < k.where.size(); ++i)
        if (k.where[i].slot < 0) constants[i] = m->cpu(f.rodataFileOffset + k.where[i].off);
      kernel->prepare(constants);
      rr.kernels.push_back(std::move(kernel));
      rr.operands.emplace_back(k.where.size(), nullptr);
    }
    regions.push_back(std::move(rr));
  }
}

void Graph::Impl::ensureBuffer(int32_t slot) {
  SlotState& s = slots[slot];
  if (s.buf) return;
  s.buf = Buffer::create(s.size);
  s.off = 0;
  ioDirty = true;
}

// Bring every descriptor and CPU operand up to date with the current scratch and bindings.
void Graph::Impl::refresh() {
  Scratch::Impl& sc = Access::of(*scratch);
  sc.commit();
  if (sc.version != scratchVersion) {
    for (size_t i = 0; i < slots.size(); ++i) {
      const Slot& p = plan->slots[i];
      if ((p.kind == kMsTemporary && !p.l2m) || p.kind == kMsIntermediate) slots[i].place(sc.mem, p.scratchOff);
    }
    scratchVersion = sc.version;
  }
  if (ioDirty) {
    struct Span { uint64_t lo, hi; bool out; size_t slot; };
    std::vector<Span> spans;
    for (size_t i = 0; i < slots.size(); ++i) {
      const Slot& p = plan->slots[i];
      if (p.kind != kMsInput && p.kind != kMsOutput) continue;
      ensureBuffer((int32_t)i);
      SlotState& s = slots[i];
      const DevMem& mem = Access::of(*s.buf).mem;
      if (mem.size < s.off || mem.size - s.off < s.size)   // image planes: strides set after binding
        throw Error("graph " + plan->info.name + ": the buffer of " + file().memspaces[p.ms].name + " holds " +
                    std::to_string(mem.size < s.off ? 0 : mem.size - s.off) + " bytes from its offset, " + std::to_string(s.size) +
                    " needed" + (p.image ? " for the strides set" : ""));
      for (uint32_t c = 0; c < plan->info.cores && c < kMaxCores; ++c)
        if (p.align > 1 && (mem.coreDev[c] + s.off) % p.align != 0)
          throw Error("graph " + plan->info.name + ": the buffer of " + file().memspaces[p.ms].name + " is not on the " +
                      std::to_string(p.align) + "-byte boundary the graph needs");
      const uint64_t va = mem.va + s.off;
      if (va != s.va || mem.bpuVa + s.off != s.bpuVa) s.place(mem, s.off);
      spans.push_back({va, va + s.size, p.kind == kMsOutput, i});
    }
    // An output sharing memory with anything else in the same run would be overwritten
    // while still being read; inputs may share freely.
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.lo < b.lo; });
    for (size_t i = 0; i < spans.size(); ++i)
      for (size_t j = i + 1; j < spans.size() && spans[j].lo < spans[i].hi; ++j)
        if (spans[i].out || spans[j].out)
          throw Error("graph " + plan->info.name + ": memory spaces " + file().memspaces[plan->slots[spans[i].slot].ms].name +
                      " and " + file().memspaces[plan->slots[spans[j].slot].ms].name +
                      " are bound to overlapping memory and one of them is an output");
    ioDirty = false;
  }
  bool patched = false;
  if (stridesDirty) {   // a plane's memory entries say how much it spans; its registers, its row stride
    for (const auto& im : plan->images)
      for (const auto& u : slots[im.slot].uses)
        patchU64(reinterpret_cast<uint8_t*>(slab.va + descs[u.first].slabOff), descs[u.first].pos[u.second].size,
                 slots[im.slot].size);
    for (const auto& r : strideRegs)
      patchU64(reinterpret_cast<uint8_t*>(slab.va + descs[r.desc].slabOff), r.pos,
               strideRegister(imageStrides[r.image][r.dim]));
    stridesDirty = false;
    patched = true;
  }
  for (auto& s : slots) {
    if (!s.dirty) continue;
    for (const auto& u : s.uses) {
      const Desc& d = descs[u.first];
      patchMemEntry(reinterpret_cast<uint8_t*>(slab.va + d.slabOff), d.pos[u.second], s.bpuVa, s.dev[d.core], s.host[d.core]);
    }
    s.dirty = false;
    patched = true;
  }
  if (patched) {
    devClean(slab.va, slab.size);
    for (auto& rr : regions)
      for (size_t k = 0; k < rr.r->ops.size(); ++k) {
        const MatMulOp& op = rr.r->ops[k];
        rr.ptrs[k] = {addr(op.out), addr(op.a), addr(op.b)};
      }
    for (auto& rr : regions)
      for (size_t k = 0; k < rr.r->kernels.size(); ++k)
        for (size_t i = 0; i < rr.r->kernels[k].where.size(); ++i) {
          const KernelOperand& w = rr.r->kernels[k].where[i];
          rr.operands[k][i] = w.slot < 0 ? m->cpu(file().rodataFileOffset + w.off) : reinterpret_cast<uint8_t*>(slots[w.slot].va + w.off);
        }
  }
}

constexpr uint64_t kBoardTaskIds = 1022;   // the driver's task id pool, for every process on the board

// Every descriptor gets a task of its own, configured once and submitted on every run. The
// task ids behind tasks are shared by every process on the board, 1022 of them, and a large
// graph compiled for four cores takes hundreds (the S600 Qwen3.5-4B prefill: 868). When the
// board has too few left, the graph keeps one task per core instead, and points it at each
// node's descriptor as the node is submitted; a graph has one BPU node on the BPU at a time,
// so that is all it needs. BPURT_TASK_RING=1 makes every graph do that.
void Graph::Impl::configure() {
  refresh();
  appliedPrio = prio;
  static const bool forceRing = [] {
    const char* e = std::getenv("BPURT_TASK_RING");
    return e && std::string(e) == "1";
  }();
  // A graph that needs more tasks than the board has ids, counting the ones this process
  // already holds, goes straight to the ring: asking the driver for them anyway would only
  // log "Can't get bpu global id" in the kernel log.
  ring = forceRing || descs.size() + liveTasks() > kBoardTaskIds;
  try {
    if (!ring)
      for (auto& d : descs) {
        d.task = taskTryAlloc();
        if (!d.task) {
          ring = true;
          freeTasks();
          break;
        }
        taskConfigure(d.task, slab.va + d.slabOff, (uint32_t)d.bytes.size());
        taskSetPriority(d.task, prio);
        if (d.bound) taskBindCore(d.task, d.core);   // the binding stays
      }
    if (ring) {
      ringTasks.assign(2 * kMaxCores, 0);
      for (const auto& d : descs) {
        uint64_t& t = ringTasks[ringKey(d)];
        if (t) continue;
        t = taskAlloc();
        loadTask(d);
      }
    }
  } catch (...) {
    freeTasks();
    throw;
  }
  configured = true;
}

// ---------------------------------------------------------------- CPU regions

void Graph::Impl::job(void* arg, uint32_t b) {
  const RegionRun& rr = *static_cast<const RegionRun*>(arg);
  for (size_t k = 0; k < rr.r->ops.size(); ++k) {
    const MatMulOp& m = rr.r->ops[k];
    const auto& p = rr.ptrs[k];
    (rr.stockMatMul ? matmulStockF32 : cpu::matmul)(
        reinterpret_cast<const float*>(p[1] + b * m.a.strides[0]), (size_t)m.a.strides[1],
        reinterpret_cast<const float*>(p[2] + b * m.b.strides[0]), (size_t)m.b.strides[1],
        reinterpret_cast<float*>(p[0] + b * m.out.strides[0]), (size_t)m.out.strides[1], (size_t)m.a.dims[1],
        (size_t)m.a.dims[2], (size_t)m.b.dims[2]);
  }
}

void Graph::Impl::runRegion(RegionRun& rr) {
  const Region& r = *rr.r;
  // The BPU wrote these since the CPU last looked; drop whatever lines the CPU still holds.
  for (const auto& x : r.reads) syncForCpu(x.slot, x.off, x.len);
  for (size_t k = 0; k < rr.kernels.size(); ++k) rr.kernels[k]->run(rr.operands[k], Threads{pool, threads});
  const uint32_t batches = (uint32_t)r.batch;
  if (!(pool && batches > 1 && r.work > kParallelWork && pool->run(&Impl::job, &rr, batches)))
    for (uint32_t b = 0; b < batches; ++b) job(&rr, b);
  // ...and the BPU reads these next.
  for (const auto& x : r.writes) syncForDevice(x.slot, x.off, x.len);
}

// ---------------------------------------------------------------- Graph

Graph::Graph(std::shared_ptr<Model> model, const std::string& name, GraphOptions options)
    : impl_(std::make_unique<Impl>()) {
  if (!model) throw Error("bpurt::Graph: no model");
  Impl& d = *impl_;
  d.model = model;
  d.m = &Access::of(*model);
  d.plan = d.m->plan(d.m->graphIndex(name));
  const GraphInfo& info = d.plan->info;
  if (!info.unsupported.empty()) {
    std::string why;
    for (const auto& u : info.unsupported) why += (why.empty() ? "" : "; ") + u;
    throw Error("graph " + name + " of " + model->path() + " cannot run here: " + why);
  }
  d.opt = options;
  const uint32_t cores = std::min(coreCount(), kMaxCores);
  if (options.core != kAnyCore && options.core >= cores)
    throw Error("graph " + name + ": GraphOptions::core " + std::to_string(options.core) + ", but this board has " +
                std::to_string(cores) + " BPU core" + (cores == 1 ? "" : "s"));
  d.scratch = options.scratch ? options.scratch : d.m->scratch;
  Access::of(*d.scratch).reserve(d.plan->scratchBytes);
  const int threads = threadsFor(options.cpu_threads);
  d.pool = threads > 1 && !d.plan->regions.empty() ? poolFor(threads) : nullptr;
  d.threads = threads;
  d.prio = options.priority;
  d.build();
  if (d.plan->l2mParts) {
    L2mArena& a = l2mArena();
    a.acquire(d.plan->l2mParts);
    d.l2mParts = d.plan->l2mParts;
    std::lock_guard<std::mutex> l(a.mu);
    for (size_t i = 0; i < d.slots.size(); ++i) {
      const Slot& p = d.plan->slots[i];
      if (p.l2m) d.slots[i].place(a.parts[p.l2mPart], p.l2mOff);
    }
  }
}

Graph::~Graph() = default;

const GraphInfo& Graph::info() const { return impl_->plan->info; }
size_t Graph::numInputs() const { return impl_->plan->info.inputs.size(); }
size_t Graph::numOutputs() const { return impl_->plan->info.outputs.size(); }

const TensorInfo& Graph::input(size_t i) const {
  if (i >= numInputs()) throw Error("input index out of range");
  return impl_->plan->info.inputs[i];
}
const TensorInfo& Graph::output(size_t i) const {
  if (i >= numOutputs()) throw Error("output index out of range");
  return impl_->plan->info.outputs[i];
}
int Graph::inputIndex(const std::string& name) const {
  const auto& v = impl_->plan->info.inputs;
  for (size_t i = 0; i < v.size(); ++i)
    if (v[i].name == name) return (int)i;
  return -1;
}
int Graph::outputIndex(const std::string& name) const {
  const auto& v = impl_->plan->info.outputs;
  for (size_t i = 0; i < v.size(); ++i)
    if (v[i].name == name) return (int)i;
  return -1;
}

std::shared_ptr<Buffer> Graph::inputBuffer(size_t i) {
  input(i);
  const int32_t s = impl_->plan->inputSlot[i];
  impl_->ensureBuffer(s);
  return impl_->slots[s].buf;
}
std::shared_ptr<Buffer> Graph::outputBuffer(size_t i) {
  output(i);
  const int32_t s = impl_->plan->outputSlot[i];
  impl_->ensureBuffer(s);
  return impl_->slots[s].buf;
}
void* Graph::inputData(size_t i) {
  auto b = inputBuffer(i);
  return static_cast<uint8_t*>(b->data()) + impl_->slots[impl_->plan->inputSlot[i]].off + input(i).offset;
}
void* Graph::outputData(size_t i) {
  auto b = outputBuffer(i);
  return static_cast<uint8_t*>(b->data()) + impl_->slots[impl_->plan->outputSlot[i]].off + output(i).offset;
}

namespace {
void bindSlot(Graph::Impl& d, int32_t slot, std::shared_ptr<Buffer> b, uint64_t off, const std::string& what) {
  if (!b) throw Error(what + ": no buffer");
  const uint64_t need = d.slots[slot].size;
  if (off > b->size() || b->size() - off < need)
    throw Error(what + ": buffer too small (" + std::to_string(b->size()) + " bytes from offset " + std::to_string(off) +
                ", " + std::to_string(need) + " needed)");
  // The compiled code assumes the space starts on this boundary; the BPU does not check.
  const uint64_t align = d.plan->slots[slot].align;
  for (uint32_t c = 0; c < d.plan->info.cores && c < kMaxCores; ++c)
    if (align > 1 && (Access::of(*b).mem.coreDev[c] + off) % align != 0)
      throw Error(what + ": offset " + std::to_string(off) + " breaks the " + std::to_string(align) + "-byte alignment the graph needs");
  auto& s = d.slots[slot];
  s.buf = std::move(b);
  s.off = off;
  d.ioDirty = true;
}
}  // namespace

void Graph::bindInput(size_t i, std::shared_ptr<Buffer> buffer, uint64_t offset) {
  const std::string what = "input " + input(i).name;   // throws for a bad index
  bindSlot(*impl_, impl_->plan->inputSlot[i], std::move(buffer), offset, what);
}
void Graph::bindOutput(size_t i, std::shared_ptr<Buffer> buffer, uint64_t offset) {
  const std::string what = "output " + output(i).name;
  bindSlot(*impl_, impl_->plan->outputSlot[i], std::move(buffer), offset, what);
}

namespace {
int32_t imageOf(const Graph::Impl& d, size_t input) {   // index into Plan::images, -1 if none
  for (size_t k = 0; k < d.plan->images.size(); ++k)
    if (d.plan->images[k].input == input) return (int32_t)k;
  return -1;
}
}  // namespace

void Graph::setInputStrides(size_t i, const std::vector<int64_t>& strides) {
  const TensorInfo& t = input(i);   // throws for a bad index
  Impl& d = *impl_;
  const int32_t k = imageOf(d, i);
  if (k < 0) {
    if (strides != t.strides) throw Error("input " + t.name + ": its strides are fixed by the model");
    return;
  }
  const uint64_t bytes = imageBytes(d.plan->images[k], strides, "input " + t.name);
  if (strides == d.imageStrides[k]) return;
  d.imageStrides[k] = strides;
  d.slots[d.plan->images[k].slot].size = bytes;
  d.stridesDirty = true;
  d.ioDirty = true;   // the binding is checked against the new size at the next run
}

std::vector<int64_t> Graph::inputStrides(size_t i) const {
  const TensorInfo& t = input(i);
  const int32_t k = imageOf(*impl_, i);
  return k < 0 ? t.strides : impl_->imageStrides[k];
}

void Graph::prepare() {
  Impl& d = *impl_;
  if (d.inFlight) throw Error("graph " + d.plan->info.name + ": prepare() while a run is pending");
  std::lock_guard<Gate> l(Access::of(*d.scratch).run);
  if (!d.configured) d.configure();
}

void Graph::Impl::releaseTurn() {
  if (!turnHeld) return;
  turnHeld = false;
  multiCoreTurn().leave();
}

// The core this run's one-core nodes go to: with kAnyCore, the one with the fewest runs of
// this process in flight (ties taken in turn), counted until wait().
void Graph::Impl::pickCore() {
  if (!anyCore) {
    runCore = opt.core == kAnyCore ? 0 : opt.core;
    return;
  }
  static std::atomic<uint32_t> turn{0};
  std::atomic<int>* load = coreLoad();
  const uint32_t start = turn.fetch_add(1, std::memory_order_relaxed) % variants;
  uint32_t best = start;
  int least = load[start].load();
  for (uint32_t j = 1; j < variants; ++j) {
    const uint32_t c = (start + j) % variants;
    const int v = load[c].load();
    if (v < least) {
      least = v;
      best = c;
    }
  }
  runCore = best;
  load[runCore].fetch_add(1);
  loadHeld = true;
}

void Graph::Impl::dropLoad() {
  if (!loadHeld) return;
  coreLoad()[runCore].fetch_sub(1);
  loadHeld = false;
}

// A BPU node: its task, or one task per core handed over together.
void Graph::Impl::submitStep(size_t i) {
  const uint32_t k = plan->steps[i].index, n = plan->bpuCores[k], first = nodeDesc[k];
  const std::string& name = file().nodes[plan->bpuNodes[k]].name;
  uint32_t submitted = 0;
  int rc = 0;
  if (n == 1) {
    const Desc& d = descs[descOf(k, 0)];
    if (ring) loadTask(d);
    rc = taskSubmit(taskOf(d), d.core);
  } else {
    if (ring)
      for (uint32_t c = 0; c < n; ++c) loadTask(descs[first + c]);
    multiCoreTurn().enter(appliedPrio);
    turnHeld = true;
    try {
      // As the vendor runtime does: lock the cores only while the tasks are handed over, so
      // that another process's multi-core tasks queue either before or after all of ours.
      CoreLock lock((1u << n) - 1);
      for (; submitted < n; ++submitted) {
        rc = taskSubmit(taskOf(descs[first + submitted]), submitted);
        if (rc != 0) break;
      }
    } catch (...) {
      releaseTurn();
      throw;
    }
    if (rc != 0) {
      // Tasks already handed over wait for the one that was not: take them back.
      for (uint32_t c = 0; c < submitted; ++c) taskCancel(taskOf(descs[first + c]));
      if (submitted) broken = true;
      releaseTurn();
    }
  }
  if (rc != 0) throw Error("node " + name + ": submitting to the BPU failed (" + std::to_string(rc) + ")");
  queued = i;
  queuedAt = Clock::now();
}

// Wait for the BPU node of step `i`, submitted before; every task of it.
void Graph::Impl::waitStep(size_t i) {
  const uint32_t k = plan->steps[i].index, n = plan->bpuCores[k];
  const int timeout = pendingOptions.timeout_ms > 0 ? pendingOptions.timeout_ms : opt.timeout_ms;
  for (uint32_t c = 0; c < n; ++c) {
    const int rc = taskWait(taskOf(descs[descOf(k, c)]), timeout);
    if (rc != 0) {
      for (uint32_t j = 0; j < n; ++j) taskCancel(taskOf(descs[descOf(k, j)]));
      queued = SIZE_MAX;
      broken = true;
      releaseTurn();
      throw Error("node " + file().nodes[plan->bpuNodes[k]].name + ": the BPU did not finish (" + std::to_string(rc) + ")");
    }
  }
  queued = SIZE_MAX;
  releaseTurn();
}

// Every step from the queued one (or the first) on, then the outputs. Called with the gate
// held; leaves inFlight to the caller.
void Graph::Impl::finishRun() {
  RunStats st;
  const size_t first = queued == SIZE_MAX ? 0 : queued;
  for (size_t i = first; i < plan->steps.size(); ++i) {
    const Step& s = plan->steps[i];
    if (s.bpu) {
      if (queued != i) submitStep(i);
      const auto submitted = queuedAt;
      waitStep(i);
      st.bpu_ms += msSince(submitted);
      ++st.bpu_segments;
      if (traceOn()) traceStep(i, submitted, Clock::now());
    } else {
      const auto t = Clock::now();
      runRegion(regions[s.index]);
      st.cpu_ms += msSince(t);
      ++st.cpu_regions;
      if (traceOn()) traceStep(i, t, Clock::now());
    }
  }
  const RunOptions& o = pendingOptions;
  if (o.invalidate_outputs) {
    if (o.invalidate.empty()) {
      for (int32_t s : plan->outputSlot) syncForCpu(s, 0, plan->slots[s].size);
    } else {
      for (size_t k : o.invalidate) {
        if (k >= plan->outputSlot.size()) throw Error("RunOptions::invalidate: output index " + std::to_string(k) + " out of range");
        const int32_t s = plan->outputSlot[k];
        syncForCpu(s, 0, plan->slots[s].size);
      }
    }
  }
  st.total_ms = msSince(runStart);
  st.core = runCore;
  stats = st;
  if (traceOn()) {
    char a[160];
    std::snprintf(a, sizeof a, "\"bpu_ms\":%.3f,\"cpu_ms\":%.3f,\"bpu_segments\":%zu,\"cpu_regions\":%zu", st.bpu_ms, st.cpu_ms,
                  st.bpu_segments, st.cpu_regions);
    traceSpan("graph", plan->info.name, runStart, Clock::now(), "\"model\":\"" + traceEscape(m->path) + "\"," + a);
  }
}

// The trace span of step `i`: a BPU node on the track of each core it ran on, or the CPU
// nodes of a region, named by their operators.
void Graph::Impl::traceStep(size_t i, Clock::time_point start, Clock::time_point end) const {
  const Step& s = plan->steps[i];
  const std::string g = "\"graph\":\"" + traceEscape(plan->info.name) + "\"";
  if (s.bpu) {
    const std::string& name = file().nodes[plan->bpuNodes[s.index]].name;
    for (uint32_t c = 0; c < plan->bpuCores[s.index]; ++c) traceBpu(descs[descOf(s.index, c)].core, name, start, end, g);
    return;
  }
  const Region& r = plan->regions[s.index];
  std::string name;
  if (!r.ops.empty()) {
    name = "native::MatMul";
    if (r.ops.size() > 1) name += " x" + std::to_string(r.ops.size());
  }
  std::string last;
  size_t run = 0;
  auto flush = [&] {
    if (last.empty()) return;
    name += (name.empty() ? "" : ", ") + last + (run > 1 ? " x" + std::to_string(run) : "");
  };
  for (const auto& k : r.kernels) {
    if (k.op == last) {
      ++run;
      continue;
    }
    flush();
    last = k.op;
    run = 1;
  }
  flush();
  traceSpan("cpu", name.empty() ? "cpu" : name, start, end, g);
}

void Graph::submit(const RunOptions& options) {
  Impl& d = *impl_;
  if (d.broken) throw Error("graph " + d.plan->info.name + ": an earlier run failed on the BPU; reset() it, or create it again");
  if (d.inFlight) throw Error("graph " + d.plan->info.name + ": submitted twice without wait()");
  Gate& gate = Access::of(*d.scratch).run;
  gate.lock();
  // L2M is scratch shared by the process's graphs: one run at a time uses it. Taken after
  // the scratch's turn, always in that order.
  if (d.l2mParts) l2mArena().run.lock();
  try {
    if (!d.configured) d.configure();
    else d.refresh();
    if (d.prio != d.appliedPrio) {
      for (auto& x : d.descs)
        if (x.task) taskSetPriority(x.task, d.prio);
      for (uint64_t t : d.ringTasks)
        if (t) taskSetPriority(t, d.prio);
      d.appliedPrio = d.prio;
    }
    d.pendingOptions = options;
    d.runStart = Clock::now();
    if (options.clean_inputs)
      for (int32_t s : d.plan->inputSlot) d.syncForDevice(s, 0, d.slots[s].size);
    d.queued = SIZE_MAX;
    d.pickCore();
    if (!d.plan->steps.empty() && d.plan->steps[0].bpu) d.submitStep(0);
  } catch (...) {
    d.dropLoad();
    if (d.l2mParts) l2mArena().run.unlock();
    gate.unlock();
    throw;
  }
  d.inFlight = true;
}

void Graph::wait() {
  Impl& d = *impl_;
  if (!d.inFlight) throw Error("graph " + d.plan->info.name + ": wait() without submit()");
  Gate& gate = Access::of(*d.scratch).run;
  try {
    d.finishRun();
  } catch (...) {
    d.dropLoad();
    d.inFlight = false;
    if (d.l2mParts) l2mArena().run.unlock();
    gate.unlock();
    throw;
  }
  d.dropLoad();
  d.inFlight = false;
  if (d.l2mParts) l2mArena().run.unlock();
  gate.unlock();
}

bool Graph::pending() const { return impl_->inFlight; }
bool Graph::broken() const { return impl_->broken; }

void Graph::reset() {
  Impl& d = *impl_;
  if (d.inFlight) throw Error("graph " + d.plan->info.name + ": reset() while a run is in flight; wait() for it first");
  Gate& gate = Access::of(*d.scratch).run;
  gate.lock();
  // The failed run cancelled its tasks; free them all (a task still running is cancelled
  // first). The next run allocates and configures new ones (configure()).
  d.freeTasks();
  d.configured = false;
  d.queued = SIZE_MAX;
  d.broken = false;
  d.ioDirty = true;
  gate.unlock();
}

void Graph::run(const RunOptions& options) {
  submit(options);
  wait();
}

const RunStats& Graph::lastRun() const { return impl_->stats; }
void Graph::setPriority(uint32_t p) { impl_->prio = p; }
uint32_t Graph::priority() const { return impl_->prio; }

}  // namespace bpurt
