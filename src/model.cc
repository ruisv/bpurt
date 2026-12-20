// Model, Buffer, Scratch, and the analysis that decides how a graph runs.
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>

#include "internal.h"

namespace bpurt {

using namespace detail;

// ---------------------------------------------------------------- dtypes

size_t dtypeSize(DType t) {
  switch (t) {
    case DType::S4x2: case DType::S8: case DType::U8: case DType::Bool: return 1;
    case DType::S16: case DType::U16: case DType::F16: return 2;
    case DType::S32: case DType::U32: case DType::F32: return 4;
    case DType::S64: case DType::U64: case DType::F64: return 8;
    default: return 0;
  }
}

const char* dtypeName(DType t) {
  switch (t) {
    case DType::S4x2: return "s4x2";
    case DType::S8: return "s8";
    case DType::U8: return "u8";
    case DType::Bool: return "bool";
    case DType::S16: return "s16";
    case DType::U16: return "u16";
    case DType::F16: return "f16";
    case DType::S32: return "s32";
    case DType::U32: return "u32";
    case DType::F32: return "f32";
    case DType::S64: return "s64";
    case DType::U64: return "u64";
    case DType::F64: return "f64";
    default: return "unknown";
  }
}

namespace {

DType dtypeOf(uint8_t tag) {
  switch (tag) {
    case kTagS4x2: return DType::S4x2;
    case kTagS8: return DType::S8;
    case kTagS16: return DType::S16;
    case kTagS32: return DType::S32;
    case kTagS64: return DType::S64;
    case kTagU8: return DType::U8;
    case kTagBool: return DType::Bool;
    case kTagU16: return DType::U16;
    case kTagU32: return DType::U32;
    case kTagU64: return DType::U64;
    case kTagF16: return DType::F16;
    case kTagF32: return DType::F32;
    case kTagF64: return DType::F64;
    default: return DType::Unknown;   // the vector unit's own formats never appear at a graph's edge
  }
}

}  // namespace

// ---------------------------------------------------------------- Buffer

namespace {

// Every live Buffer by the CPU address of its first byte, for Buffer::containing(). Wrapped
// memory may overlap (two planes of one frame, or the same bytes twice), hence a multimap.
struct BufferIndex {
  struct Entry {
    const Buffer* raw;
    std::weak_ptr<Buffer> w;
  };
  std::mutex mu;
  std::multimap<uint64_t, Entry> byStart;
};
BufferIndex& bufferIndex() {
  static BufferIndex* i = new BufferIndex;   // never destroyed: buffers may outlive static destruction
  return *i;
}
std::shared_ptr<Buffer> indexed(std::shared_ptr<Buffer> b) {
  BufferIndex& x = bufferIndex();
  std::lock_guard<std::mutex> l(x.mu);
  x.byStart.insert({reinterpret_cast<uint64_t>(b->data()), BufferIndex::Entry{b.get(), b}});
  return b;
}

}  // namespace

std::shared_ptr<Buffer> Buffer::create(uint64_t size) {
  std::shared_ptr<Buffer> b(new Buffer);
  b->impl_ = std::make_unique<Impl>();
  b->impl_->mem = devAlloc(size, kMemCacheable, "bpurt_buffer");
  return indexed(std::move(b));
}

std::shared_ptr<Buffer> Buffer::containing(const void* p, uint64_t* offset) {
  const uint64_t a = reinterpret_cast<uint64_t>(p);
  BufferIndex& x = bufferIndex();
  std::lock_guard<std::mutex> l(x.mu);
  for (auto it = x.byStart.upper_bound(a); it != x.byStart.begin();) {
    --it;
    if (a - it->first >= it->second.raw->size()) continue;   // starts below p but ends before it
    std::shared_ptr<Buffer> b = it->second.w.lock();
    if (!b) continue;                                        // being destroyed
    if (offset) *offset = a - it->first;
    return b;
  }
  return nullptr;
}
std::shared_ptr<Buffer> Buffer::wrap(ExternalMemory e) {
  if (!e.data || !e.size) throw Error("Buffer::wrap: no memory given");
  if (!e.clean != !e.invalidate) throw Error("Buffer::wrap: give both cache functions or neither");
  std::shared_ptr<Buffer> b(new Buffer);
  b->impl_ = std::make_unique<Impl>();
  b->impl_->mem = devMapExternal(reinterpret_cast<uint64_t>(e.data), e.size);
  b->impl_->external = true;
  b->impl_->ext = std::move(e);
  return indexed(std::move(b));
}
Buffer::~Buffer() {
  if (!impl_) return;
  BufferIndex& x = bufferIndex();
  std::lock_guard<std::mutex> l(x.mu);
  auto range = x.byStart.equal_range(reinterpret_cast<uint64_t>(data()));
  for (auto it = range.first; it != range.second; ++it)
    if (it->second.raw == this) {
      x.byStart.erase(it);
      break;
    }
}
void* Buffer::data() const { return reinterpret_cast<void*>(impl_->mem.va); }
uint64_t Buffer::size() const { return impl_->mem.size; }
uint64_t Buffer::deviceAddress() const { return impl_->mem.dev; }

void Buffer::clean(uint64_t offset, uint64_t length) const {
  if (offset >= impl_->mem.size) return;
  length = std::min(length, impl_->mem.size - offset);
  if (impl_->ext.clean) impl_->ext.clean(offset, length);
  else devClean(impl_->mem.va + offset, length);
}
void Buffer::invalidate(uint64_t offset, uint64_t length) const {
  if (offset >= impl_->mem.size) return;
  length = std::min(length, impl_->mem.size - offset);
  if (impl_->ext.invalidate) impl_->ext.invalidate(offset, length);
  else devInvalidate(impl_->mem.va + offset, length);
}

// ---------------------------------------------------------------- Scratch

Scratch::Scratch() : impl_(std::make_unique<Impl>()) {}
Scratch::~Scratch() = default;
std::shared_ptr<Scratch> Scratch::create() { return std::shared_ptr<Scratch>(new Scratch); }
uint64_t Scratch::size() const {
  std::lock_guard<std::mutex> l(impl_->mu);
  return impl_->mem.size;
}

// ---------------------------------------------------------------- analysis

namespace detail {

namespace {

bool overlaps(const TensorRef& x, const TensorRef& y) {
  return x.slot >= 0 && x.slot == y.slot && x.off < y.off + y.span && y.off < x.off + x.span;
}
bool sameTensor(const TensorRef& x, const TensorRef& y) {
  return x.slot == y.slot && x.off == y.off && std::equal(x.dims, x.dims + 3, y.dims) &&
         std::equal(x.strides, x.strides + 3, y.strides);
}

// May `q` join `r` and run batch-parallel with it? See Region in internal.h.
bool fusable(const Region& r, const MatMulOp& q) {
  for (const auto& p : r.ops) {
    for (const TensorRef* t : {&p.out, &p.a, &p.b})
      if (overlaps(q.out, *t)) return false;
    for (const TensorRef* t : {&q.a, &q.b})
      if (overlaps(*t, p.out) && !sameTensor(*t, p.out)) return false;
  }
  return true;
}

void mergeRanges(std::vector<Range>& v) {
  std::sort(v.begin(), v.end(), [](const Range& a, const Range& b) {
    return a.slot != b.slot ? a.slot < b.slot : a.off < b.off;
  });
  std::vector<Range> out;
  for (const Range& r : v) {
    if (!out.empty() && out.back().slot == r.slot && r.off <= out.back().off + out.back().len) {
      out.back().len = std::max(out.back().len, r.off + r.len - out.back().off);
    } else {
      out.push_back(r);
    }
  }
  v.swap(out);
}

}  // namespace

Plan analyze(const HbmFile& f, uint32_t gi) {
  Plan p;
  p.graph = gi;
  const GraphMeta& g = f.graphs[gi];
  GraphInfo& info = p.info;
  info.name = g.name;
  info.description = g.description;
  auto refuse = [&](const std::string& why) {
    if (std::find(info.unsupported.begin(), info.unsupported.end(), why) == info.unsupported.end())
      info.unsupported.push_back(why);
  };

  // A test hook: files listed in BPURT_REFUSE (paths separated by ':') are refused, so that a
  // program's way around a file bpurt cannot run (the vendor runtime, say) can be tested with
  // any model.
  if (const char* list = std::getenv("BPURT_REFUSE")) {
    char here[PATH_MAX];
    const bool known = ::realpath(f.path.c_str(), here) != nullptr;
    std::string all = list;
    for (size_t at = 0; at <= all.size();) {
      const size_t end = std::min(all.find(':', at), all.size());
      const std::string one = all.substr(at, end - at);
      char there[PATH_MAX];
      if (!one.empty() && known && ::realpath(one.c_str(), there) && std::strcmp(here, there) == 0)
        refuse("listed in BPURT_REFUSE");
      at = end + 1;
    }
  }

  // nash-e (S100) files differ from nash-m (S100P) ones in their instructions, not in anything
  // this module builds: on an S100P the vendor runtime hands libbpu the same descriptor for
  // both (feature word 0xe included) and runs nash-e code as it is. nash-p (S600) has its own
  // feature word. Which of them this board runs is checked when the model is opened.
  if (f.marchName != "nash-m" && f.marchName != "nash-e" && f.marchName != "nash-p")
    refuse("built for " + f.marchName + "; only nash-m, nash-e and nash-p code is supported so far");
  if (g.unknown) refuse("the graph record has fields this reader does not know");

  // ---- memory spaces
  p.slotOf.assign(f.memspaces.size(), -1);
  for (uint32_t ms : g.memspaces) {
    const Memspace& m = f.memspaces[ms];
    if (m.unknown) refuse("memory space " + m.name + " has fields this reader does not know");
    if (m.location == kLocL1m) continue;   // on-chip memory the hardware addresses itself
    const bool l2m = m.location == kLocL2m;   // the BPU's on-chip L2 memory, see L2mArena
    if (l2m && (f.marchName != "nash-p" || m.kind != kMsTemporary)) {
      refuse("memory space " + m.name + " is in L2M, which is only known as nash-p scratch (temporary) memory");
      continue;
    }
    if (m.location != kLocDdr && !l2m) {
      refuse("memory space " + m.name + " is in location " + std::to_string(m.location) + ", which this module does not know");
      continue;
    }
    if (m.kind == kMsConstant) continue;   // the model image
    const bool image = m.kind == kMsInputPyramidY || m.kind == kMsInputPyramidUV;   // an NV12 plane, see image.h
    if (!image && m.kind != kMsInput && m.kind != kMsOutput && m.kind != kMsTemporary && m.kind != kMsIntermediate) {
      refuse("memory space " + m.name + " of unknown kind " + std::to_string(m.kind));
      continue;
    }
    if (p.slotOf[ms] >= 0) continue;
    p.slotOf[ms] = (int32_t)p.slots.size();
    Slot s;
    s.ms = ms;
    s.kind = image ? (uint32_t)kMsInput : m.kind;
    s.image = image;
    s.size = m.size;
    s.align = m.alignment;
    s.l2m = l2m;
    p.slots.push_back(s);
  }

  // ---- inputs and outputs
  auto tensor = [&](uint32_t vi, bool input) {
    const Variable& v = f.variables[vi];
    TensorInfo t;
    t.name = v.name;
    t.offset = v.offset;
    t.alignment = f.memspaces[v.memspace].alignment;
    const Type& ty = f.types[v.type];
    const int32_t slot = p.slotOf[v.memspace];
    (input ? p.inputSlot : p.outputSlot).push_back(slot);
    if (ty.tag != kTagTensor) {
      refuse("graph " + std::string(input ? "input " : "output ") + v.name + " is not a tensor");
      return t;
    }
    t.dtype = dtypeOf(f.elemTag(ty));
    t.dims = ty.dims;
    t.strides = ty.strides;
    t.byte_size = ty.memSize;
    t.buffer_size = f.memspaces[v.memspace].size;
    if (ty.quant >= 0) {
      const Quant& q = f.quants[ty.quant];
      t.scales = q.scales;
      t.zero_points = q.zeroPoints;
      t.quant_axis = q.scales.size() > 1 ? q.axis : -1;
    }
    if (ty.unknown || v.unknown)
      refuse("tensor " + v.name + " carries quantisation or encoding data this reader cannot decode");
    if (t.dtype == DType::Unknown) refuse("tensor " + v.name + " has an element type this module does not know");
    if (input && (v.semantic == kSemImageY || v.semantic == kSemImageUV)) {
      const std::string why = planImageInput(f, p, (uint32_t)info.inputs.size(), vi, &t);
      if (!why.empty()) refuse(why);
      return t;
    }
    if (v.semantic != kSemNormal) refuse("tensor " + v.name + " has semantic " + std::to_string(v.semantic) + ", which this module does not know");
    if (slot >= 0 && p.slots[slot].image) refuse("tensor " + v.name + " lies in an image memory space but is no image plane");
    for (size_t k = 0; k < t.dims.size(); ++k)
      if (t.dims[k] == kDynamic || t.strides[k] == kDynamic) refuse("tensor " + v.name + " has a dynamic shape or stride");
    if (slot < 0 || p.slots[slot].kind != (input ? kMsInput : kMsOutput)) {
      refuse("tensor " + v.name + " is not in an " + (input ? "input" : "output") + " memory space");
      return t;
    }
    // The type's size is the elements' extent rounded up (to 256 bytes in the files seen). A
    // graph compiled for several cores can give the tensor a memory space that holds every
    // element but not that rounding: TopK 900 of 4096, f32 [1,900], is 3600 bytes, its type
    // says 3840 and its space is 3712. Only the elements have to fit; the size reported is
    // then what the space holds from the tensor on.
    uint64_t span = dtypeSize(t.dtype);
    bool dynamic = false;
    for (size_t k = 0; k < t.dims.size(); ++k) {
      if (t.dims[k] == kDynamic || t.strides[k] == kDynamic) { dynamic = true; break; }
      if (t.dims[k] <= 0) { span = 0; break; }
      span += (uint64_t)(t.dims[k] - 1) * (uint64_t)t.strides[k];
    }
    if (dynamic) return t;   // refused above
    if (t.offset > t.buffer_size || span > t.buffer_size - t.offset)
      refuse("tensor " + v.name + " extends past its memory space");
    else if (t.byte_size > t.buffer_size - t.offset)
      t.byte_size = t.buffer_size - t.offset;
    return t;
  };
  for (uint32_t vi : g.inputs) info.inputs.push_back(tensor(vi, true));
  for (uint32_t vi : g.outputs) info.outputs.push_back(tensor(vi, false));

  // ---- nodes
  std::set<std::string> ops;
  int32_t open = -1;   // the region still accepting MatMuls (none right after a BPU node)
  // A MatMul operand as [batch, rows, cols]: a matrix is one batch; the dimensions before the
  // last two are folded into one batch dimension, which they must step through as one.
  auto ref = [&](uint32_t vi, TensorRef* r) -> bool {
    const Variable& v = f.variables[vi];
    const Type& ty = f.types[v.type];
    const size_t rank = ty.dims.size();
    if (ty.tag != kTagTensor || rank < 2 || f.elemTag(ty) != kTagF32) return false;
    for (size_t k = 0; k < rank; ++k)
      if (ty.dims[k] <= 0 || ty.dims[k] == kDynamic || ty.strides[k] == kDynamic) return false;
    int64_t batch = 1, bstride = 0, prevStride = 0;
    for (size_t k = 0; k + 2 < rank; ++k) {
      if (ty.dims[k] == 1) continue;
      if (batch > 1 && prevStride != ty.strides[k] * ty.dims[k]) return false;
      batch *= ty.dims[k];
      bstride = ty.strides[k];
      prevStride = ty.strides[k];
    }
    r->dims[0] = batch;
    r->strides[0] = bstride;
    for (int k = 1; k < 3; ++k) {
      r->dims[k] = ty.dims[rank - 3 + k];
      r->strides[k] = ty.strides[rank - 3 + k];
    }
    if (r->strides[2] != 4 || r->strides[1] <= 0 || r->strides[0] < 0) return false;   // rows of contiguous floats
    const Memspace& m = f.memspaces[v.memspace];
    r->slot = m.kind == kMsConstant ? -1 : p.slotOf[v.memspace];
    if (m.kind != kMsConstant && r->slot < 0) return false;
    if (r->slot >= 0 && p.slots[r->slot].l2m) return false;   // BPU scratch; the vendor runtime keeps CPU nodes out of it too
    r->off = v.offset;
    r->span = ty.memSize;
    // The kernel reads and writes through raw pointers: the operand must lie inside its space.
    const uint64_t room = r->slot < 0 ? f.rodataSize : p.slots[r->slot].size;
    return r->span > 0 && r->off <= room && r->span <= room - r->off;
  };
  for (uint32_t ni : g.nodes) {
    const Node& n = f.nodes[ni];
    if (n.unknown) refuse("node " + n.name + " has fields or register kinds this reader does not know");
    if (n.device == kDevBpu) {
      ++info.bpu_nodes;
      const std::string spu = checkSpuCalls(f, n);
      if (!spu.empty()) refuse(spu);
      std::set<uint32_t> cores;
      for (const auto& t : n.tasks) {
        cores.insert(t.core);
        for (const auto& r : t.regs) {
          if (r.kind == kRegTensorStride) {
            const std::string why = checkStrideDemand(f, p, r);
            if (!why.empty()) refuse("node " + n.name + ": " + why);
          }
          if (r.kind == kRegMemspace && f.memspaces[r.memspace].kind != kMsConstant && p.slotOf[r.memspace] < 0)
            refuse("node " + n.name + " uses memory space " + f.memspaces[r.memspace].name + " the graph does not list");
          // The address a task is given for a peer core was only observed for nash-p.
          if (r.kind == kRegCoreBase && (f.marchName != "nash-p" || r.core >= kMaxCores))
            refuse("node " + n.name + " addresses a peer core, which is only known for nash-p cores 0..3");
        }
      }
      if (n.tasks.empty()) refuse("BPU node " + n.name + " has no tasks");
      // One task per core, cores 0 .. n-1: anything else was never seen.
      if (!cores.empty() && (*cores.rbegin() + 1 != cores.size() || cores.size() > kMaxCores))
        refuse("BPU node " + n.name + " runs on cores that are not 0 .. n-1");
      info.cores = std::max(info.cores, cores.size());
      info.bpu_tasks += cores.size();
      p.steps.push_back({true, (uint32_t)p.bpuNodes.size()});
      p.bpuNodes.push_back(ni);
      p.bpuCores.push_back((uint32_t)std::max<size_t>(cores.size(), 1));
      open = -1;
      continue;
    }
    if (n.device != kDevCpu) {
      refuse("node " + n.name + " runs on device " + std::to_string(n.device));
      continue;
    }
    ++info.cpu_nodes;
    const std::string op = n.op.substr(0, n.op.find('('));
    ops.insert(op);
    // The kernels here work on stored values as plain numbers; one that met a quantised
    // operand would have to apply its scale, so none is allowed to yet.
    bool quantised = false;
    for (uint32_t vi : n.params) {
      const Type& ty = f.types[f.variables[vi].type];
      quantised = quantised || (ty.tag == kTagTensor && ty.quant >= 0);
    }
    if (quantised && !kernelTakesStoredValues(op)) {
      refuse("CPU operator " + op + " (node " + n.name + ") has a quantised operand");
      continue;
    }
    size_t nOut = 0;
    for (const auto& v : n.vars) nOut += v.usage == kUseOutput;
    if (op == "native::View" && n.params.size() >= 2 && n.params.size() <= 5 && nOut == 1) {
      // A view only re-describes bytes. When the compiler placed its output on its input
      // (same space, same offset, same extent) there is nothing to do. A view of one result
      // of a node with several lists all of them as its inputs — native::View(Tensor, Tensor)
      // after a Sort, its output on the values or on the indices — and the vendor's View
      // kernels, for one to four inputs, all return without touching memory.
      const Variable& o = f.variables[n.params[0]];
      const Type& to = f.types[o.type];
      bool onInput = false;
      for (size_t k = 1; k < n.params.size() && !onInput; ++k) {
        const Variable& i = f.variables[n.params[k]];
        const Type& ti = f.types[i.type];
        onInput = to.tag == kTagTensor && ti.tag == kTagTensor && o.memspace == i.memspace && o.offset == i.offset &&
                  to.memSize == ti.memSize && f.elemTag(to) == f.elemTag(ti);
      }
      if (onInput) continue;
      // otherwise refused below, with the reason (cpu_kernels.cc)
    }
    if (op == "native::MatMul" && n.params.size() == 3 && nOut == 1) {
      MatMulOp m;
      bool ok = ref(n.params[0], &m.out) && ref(n.params[1], &m.a) && ref(n.params[2], &m.b) && m.out.slot >= 0 &&
                m.a.dims[1] == m.out.dims[1] && m.b.dims[2] == m.out.dims[2] && m.a.dims[2] == m.b.dims[1];
      // A side with one batch is used for every batch of the output (numpy broadcasting).
      for (TensorRef* t : {&m.a, &m.b}) {
        if (!ok || t->dims[0] == m.out.dims[0]) continue;
        ok = t->dims[0] == 1;
        t->dims[0] = m.out.dims[0];
        t->strides[0] = 0;
      }
      if (!ok) {
        refuse("native::MatMul " + n.name + " is not an f32 [..,m,k] x [..,k,n] product with contiguous rows");
        continue;
      }
      if (overlaps(m.out, m.a) || overlaps(m.out, m.b)) {
        refuse("native::MatMul " + n.name + " writes over its own input");
        continue;
      }
      if (open >= 0 && p.regions[open].batch == m.out.dims[0] && fusable(p.regions[open], m)) {
        p.regions[open].ops.push_back(m);
      } else {
        open = (int32_t)p.regions.size();
        Region r;
        r.batch = m.out.dims[0];
        r.ops.push_back(m);
        p.regions.push_back(std::move(r));
        p.steps.push_back({false, (uint32_t)open});
      }
      continue;
    }
    // The other operators with a kernel here (cpu_kernels.h).
    std::string why;
    if (planKernelNode(f, p, ni, &why)) {
      open = -1;
      continue;
    }
    refuse(why.empty() ? "CPU operator " + n.op + " (node " + n.name + ") has no kernel here" : "CPU operator " + why);
  }
  info.cpu_ops.assign(ops.begin(), ops.end());
  for (const auto& s : p.slots) {
    bool held = false;
    for (const auto& im : p.images) held = held || p.slots[im.slot].ms == s.ms;
    if (s.image && !held) refuse("image memory space " + f.memspaces[s.ms].name + " holds no image input of the graph");
  }
  // Every image graph run so far was single-core; how the stride registers of several cores'
  // descriptors are set was never observed.
  if (!p.images.empty() && info.cores > 1)
    refuse("image inputs in a graph compiled for " + std::to_string(info.cores) + " BPU cores; only single-core ones have been run");
  if (info.cores > 1 && f.marchName != "nash-p")
    refuse("compiled for " + std::to_string(info.cores) + " BPU cores; multi-core graphs are only known for nash-p");

  // ---- the cache maintenance each CPU region needs
  for (auto& r : p.regions) {
    for (size_t i = 0; i < r.ops.size(); ++i) {
      const MatMulOp& m = r.ops[i];
      r.work += (uint64_t)m.out.dims[0] * m.a.dims[1] * m.a.dims[2] * m.b.dims[2];
      r.writes.push_back({m.out.slot, m.out.off, m.out.span});
      for (const TensorRef* t : {&m.a, &m.b}) {
        if (t->slot < 0) continue;   // constants are never written
        bool produced = false;       // made by an earlier op of this region: still in our cache
        for (size_t j = 0; j < i; ++j) produced = produced || sameTensor(*t, r.ops[j].out);
        if (!produced) r.reads.push_back({t->slot, t->off, t->span});
      }
    }
    mergeRanges(r.reads);
    mergeRanges(r.writes);
  }

  // ---- scratch layout: intermediates side by side, then the temporaries
  // Every space starts on a page of the scratch; no file seen asks for more than that.
  for (const auto& s : p.slots)
    if ((s.kind == kMsIntermediate || (s.kind == kMsTemporary && !s.l2m)) && s.align > kPage)
      refuse("memory space " + f.memspaces[s.ms].name + " needs " + std::to_string(s.align) +
             "-byte alignment; scratch spaces are placed on 4 KiB boundaries");
  uint64_t inter = 0;
  for (auto& s : p.slots)
    if (s.kind == kMsIntermediate) {
      s.scratchOff = inter;
      inter += alignUp(s.size, kPage);
      info.intermediate_bytes += s.size;
    }
  // Temporaries belong to one node each and nodes run one after another, so every node's
  // temporaries start at the same place. Should a temporary space be shared by nodes at
  // different positions, they all get their own room instead.
  std::vector<int64_t> tOff(p.slots.size(), -1);
  bool clash = false;
  uint64_t tMax = 0;
  for (uint32_t ni : p.bpuNodes) {
    uint64_t off = 0;
    for (uint32_t ms : f.nodes[ni].memspaces) {
      const int32_t s = p.slotOf[ms];
      if (s < 0 || p.slots[s].kind != kMsTemporary || p.slots[s].l2m) continue;
      if (tOff[s] >= 0 && (uint64_t)tOff[s] != off) clash = true;
      if (tOff[s] < 0) tOff[s] = (int64_t)off;
      off += alignUp(p.slots[s].size, kPage);
      tMax = std::max(tMax, off);
    }
  }
  if (clash) tMax = 0;
  for (size_t s = 0; s < p.slots.size(); ++s)
    if (p.slots[s].kind == kMsTemporary && !p.slots[s].l2m && (clash || tOff[s] < 0)) {   // each gets its own room
      tOff[s] = (int64_t)tMax;
      tMax += alignUp(p.slots[s].size, kPage);
    }
  const uint64_t tempBase = alignUp(inter, kPage);
  for (size_t s = 0; s < p.slots.size(); ++s)
    if (p.slots[s].kind == kMsTemporary && !p.slots[s].l2m) p.slots[s].scratchOff = tempBase + (uint64_t)tOff[s];
  info.temporary_bytes = tMax;
  p.scratchBytes = tempBase + tMax;

  // ---- L2M temporaries: as the vendor runtime lays them out (see L2mArena). Each node in
  // turn from an empty arena: in the order the node lists them, each in the first partition
  // with room left, at the space's alignment.
  std::vector<bool> placed(p.slots.size(), false);
  for (uint32_t ni : p.bpuNodes) {
    uint64_t used[kL2mParts] = {0, 0, 0, 0};
    for (uint32_t ms : f.nodes[ni].memspaces) {
      const int32_t s = p.slotOf[ms];
      if (s < 0 || !p.slots[s].l2m) continue;
      Slot& sl = p.slots[s];
      if (placed[s]) {   // never seen: a node's L2M spaces have been its own
        refuse("L2M space " + f.memspaces[ms].name + " is used by more than one BPU node");
        continue;
      }
      placed[s] = true;
      const uint64_t a = std::max<uint64_t>(sl.align, 1);
      uint32_t k = 0;
      while (k < kL2mParts && alignUp(used[k], a) + sl.size > kL2mPartBytes) ++k;
      if (k == kL2mParts) {
        refuse("L2M space " + f.memspaces[ms].name + " (" + std::to_string(sl.size) + " bytes) does not fit the " +
               std::to_string(kL2mParts) + " partitions of " + std::to_string(kL2mPartBytes >> 20) + " MiB the S600's L2M is used as");
        continue;
      }
      sl.l2mPart = k;
      sl.l2mOff = alignUp(used[k], a);
      used[k] = sl.l2mOff + sl.size;
      p.l2mParts = std::max(p.l2mParts, k + 1);
    }
  }
  for (size_t s = 0; s < p.slots.size(); ++s)
    if (p.slots[s].l2m && !placed[s]) refuse("L2M space " + f.memspaces[p.slots[s].ms].name + " is used by no BPU node");
  return p;
}

}  // namespace detail

// ---------------------------------------------------------------- Model

namespace {

std::mutex& registryMutex() {
  static std::mutex m;
  return m;
}
std::map<std::string, std::weak_ptr<Model>>& registry() {
  static auto* r = new std::map<std::string, std::weak_ptr<Model>>;
  return *r;
}

std::string canonical(const std::string& path) {
  char buf[PATH_MAX];
  if (!::realpath(path.c_str(), buf)) throw Error(path + ": " + std::strerror(errno));
  return buf;
}

// Read `size` bytes of the file from `off` on into `dst`. Several GB at times, so in chunks.
void readFile(const std::string& path, uint64_t off, uint8_t* dst, uint64_t size) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw Error(path + ": cannot open: " + std::strerror(errno));
  uint64_t done = 0;
  while (done < size) {
    const size_t want = (size_t)std::min<uint64_t>(size - done, 64ull << 20);
    const ssize_t got = ::pread(fd, dst + done, want, (off_t)(off + done));
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) {
      ::close(fd);
      throw Error(path + ": read failed");
    }
    done += (uint64_t)got;
  }
  ::close(fd);
}

bool imageCheck = false;   // see setImageCheck()

// One block of the image: the file bytes [off, off + len) with kImagePad of zeros either side.
ImageBlock loadBlock(const std::string& path, uint64_t off, uint64_t len) {
  ImageBlock b;
  b.fileOff = off;
  b.len = len;
  b.memOff = kImagePad;
  const uint64_t size = imageBlockBytes(len);
  b.mem = devAlloc(size, kMemCacheable | kMemShared, "bpurt_model", /*zero=*/false);
  uint8_t* base = reinterpret_cast<uint8_t*>(b.mem.va);
  std::memset(base, 0, kImagePad);
  std::memset(base + kImagePad + len, 0, size - kImagePad - len);
  try {
    readFile(path, off, base + kImagePad, len);
  } catch (...) {
    devFree(b.mem);
    throw;
  }
  return b;
}

// Does [off, off + len) lie inside [lo, hi)?
bool inside(uint64_t off, uint64_t len, uint64_t lo, uint64_t hi) { return off >= lo && off <= hi && len <= hi - off; }

}  // namespace

std::vector<std::pair<uint64_t, uint64_t>> detail::imageLayout(const HbmFile& f, const LoadOptions& options) {
  // The file goes into BPU memory as it is, 640 KiB in; instructions, constants and
  // vector-unit tables are used where they lie. Only the relocated words change.
  //
  // Instructions address the constants relative to one base register, so the constants
  // must stay in one piece; what can go elsewhere is everything else. A large file is
  // therefore loaded as two blocks: its constants, and the part after them (instructions,
  // vector-unit code and tables). The headers and metadata before the constants are not
  // needed by the BPU and are left out. Two blocks keep the largest allocation below the
  // next power of two where the whole file would just exceed one (the 4B models: 4 GiB + 3
  // MB), which is what the host-side IOVA of a mapping gets aligned to. The split is made
  // only when every relocation and every function's instructions fall inside a block.
  const uint64_t roLo = f.rodataFileOffset, roHi = f.rodataFileOffset + f.rodataSize;
  if (imageCheck) {   // the test hook, see setImageCheck()
    std::vector<std::pair<uint64_t, uint64_t>> v{{0, f.fileSize}};
    if (f.rodataSize) v.push_back({roLo, f.rodataSize});
    return v;
  }
  const uint64_t whole = alignUp(f.fileSize + 2 * kImagePad, 64 * 1024);
  bool split = options.one_block_max && whole > options.one_block_max && f.rodataSize > 0 && roHi < f.fileSize;
  for (const Reloc& r : f.relocs) {
    if (!split) break;
    const uint64_t to = r.target + (uint64_t)r.addend;
    split = (inside(r.writeAt, 4, roLo, roHi) || inside(r.writeAt, 4, roHi, f.fileSize)) &&
            (inside(to, 0, roLo, roHi) == inside(r.target, 0, roLo, roHi)) &&
            (inside(r.target, 0, roLo, roHi) || inside(r.target, 0, roHi, f.fileSize));
  }
  for (const Node& n : f.nodes)
    for (const BpuTask& t : n.tasks) split = split && inside(t.instrFileOffset, t.instrSize, roHi, f.fileSize);
  if (!split) return {{0, f.fileSize}};
  return {{roLo, f.rodataSize}, {roHi, f.fileSize - roHi}};
}

uint64_t detail::imageBlockBytes(uint64_t len) { return alignUp(len + 2 * kImagePad, 64 * 1024); }

Model::Model() : impl_(std::make_unique<Impl>()) {}

// The registry entry is left behind: open() replaces an expired one. Taking the registry
// lock here would deadlock when a load fails inside open(), which holds it.
Model::~Model() = default;

std::shared_ptr<Model> Model::open(const std::string& path, const LoadOptions& options) {
  const std::string key = canonical(path);
  std::lock_guard<std::mutex> l(registryMutex());
  auto it = registry().find(key);
  if (it != registry().end())
    if (auto m = it->second.lock()) return m;

  std::shared_ptr<Model> m(new Model);
  Impl& d = *m->impl_;
  d.path = key;
  d.file = std::make_unique<HbmFile>(key);
  const HbmFile& f = *d.file;
  d.coreBase = coreBaseValues(f.marchName);

  for (const auto& piece : imageLayout(f, options)) {
    d.image.blocks.push_back(loadBlock(key, piece.first, piece.second));
    // The test hook's whole-file block: zero the constants in it (see setImageCheck()).
    if (imageCheck && piece.first == 0 && f.rodataSize)
      std::memset(reinterpret_cast<uint8_t*>(d.image.blocks[0].mem.va + kImagePad + f.rodataFileOffset), 0, f.rodataSize);
  }
  const uint32_t cores = std::min(coreCount(), kMaxCores);
  for (const ImageBlock& b : d.image.blocks) {
    // Relocated words hold device addresses that every core must see the same; descriptors
    // carry addresses computed as block base + offset. Make sure that is how the driver
    // mapped each block.
    const uint64_t probe = b.len / 2;
    for (uint32_t c = 0; c < cores; ++c) {
      if (b.mem.coreDev[c] != b.mem.coreDev[0])
        throw Error(key + ": the model's BPU memory does not have one device address on every core");
      if (devIovaOf(b.mem.va + b.memOff + probe, c) != b.mem.coreDev[c] + b.memOff + probe ||
          hostIovaOf(b.mem.va + b.memOff + probe, c) != b.mem.coreHost[c] + b.memOff + probe)
        throw Error(key + ": the BPU mapping of the model's memory is not linear");
    }
  }
  for (const Reloc& r : f.relocs) {
    const uint64_t to = d.image.at(r.target, 0, 0).dev + (uint64_t)r.addend;
    const uint32_t v = (uint32_t)(to >> r.shift);
    std::memcpy(d.cpu(r.writeAt), &v, 4);
  }
  for (const ImageBlock& b : d.image.blocks) devClean(b.mem.va, b.mem.size);
  if (!f.spuElf.empty()) d.spuCode = &spuCodeCopy(f.spuElf);
  d.scratch = Scratch::create();
  registry()[key] = m;
  return m;
}

const std::string& Model::path() const { return impl_->path; }
const std::string& Model::march() const { return impl_->file->marchName; }
const std::string& Model::toolkit() const { return impl_->file->toolkit; }
uint64_t Model::imageBytes() const {
  uint64_t n = 0;
  for (const auto& b : impl_->image.blocks) n += b.mem.size;
  return n;
}
std::vector<uint64_t> Model::imageBlocks() const {
  std::vector<uint64_t> v;
  for (const auto& b : impl_->image.blocks) v.push_back(b.mem.size);
  return v;
}
std::shared_ptr<Scratch> Model::scratch() const { return impl_->scratch; }

std::vector<std::string> Model::graphNames() const {
  std::vector<std::string> v;
  for (const auto& g : impl_->file->graphs) v.push_back(g.name);
  return v;
}

MemEntry detail::ImageMap::at(uint64_t off, uint64_t len, uint32_t core) const {
  // The last block holding the range: the test hook's copy of the constants comes after the
  // whole file and is preferred.
  for (size_t i = blocks.size(); i-- > 0;) {
    const ImageBlock& b = blocks[i];
    if (!inside(off, len, b.fileOff, b.fileOff + b.len)) continue;
    const uint64_t o = b.memOff + (off - b.fileOff);
    return {b.mem.va + o, len, b.mem.coreDev[core] + o, b.mem.coreHost[core] + o};
  }
  throw Error("file bytes " + std::to_string(off) + " + " + std::to_string(len) + " are not loaded in one piece");
}

std::vector<uint64_t> detail::coreBaseValues(const std::string& march) {
  std::vector<uint64_t> v;
  if (march != "nash-p") return v;
  const uint32_t cores = std::min(coreCount(), kMaxCores);
  for (uint32_t c = 0; c < cores; ++c) {
    const int32_t phy = corePhysical(c);
    if (phy < 0) break;
    v.push_back(0x2800000ull + 0x100000ull * (uint64_t)phy);
  }
  return v;
}

void detail::setImageCheck(bool on) { imageCheck = on; }

namespace {
// What a file needs from the board it runs on, added to `info.unsupported` where this board
// falls short. `peers`: how many cores a multi-core graph can be given peer addresses for.
void refuseForBoard(const HbmFile& f, size_t peers, GraphInfo* info) {
  const uint32_t cores = coreCount();
  auto refuse = [&](const std::string& why) { info->unsupported.push_back(why); };
  if (f.marchName == "nash-p" && cores < 2)
    refuse("built for nash-p (S600); this board has " + std::to_string(cores) + " BPU core");
  if (f.marchName != "nash-p" && cores > 1)
    refuse("built for " + f.marchName + "; this board has " + std::to_string(cores) + " BPU cores (nash-p)");
  if (info->cores > cores)
    refuse("compiled for " + std::to_string(info->cores) + " BPU cores; this board has " + std::to_string(cores));
  else if (info->cores > 1 && peers < info->cores)
    refuse("compiled for " + std::to_string(info->cores) + " BPU cores; libbpu gives no hardware index for some of them");
}
}  // namespace

uint32_t Model::Impl::graphIndex(const std::string& name) const {
  for (uint32_t i = 0; i < file->graphs.size(); ++i)
    if (file->graphs[i].name == name) return i;
  throw Error(path + ": no graph named " + name);
}

std::shared_ptr<const Plan> Model::Impl::plan(uint32_t graph) {
  std::lock_guard<std::mutex> l(mu);
  auto it = plans.find(graph);
  if (it != plans.end()) return it->second;
  Plan x = analyze(*file, graph);
  refuseForBoard(*file, coreBase.size(), &x.info);
  auto p = std::make_shared<const Plan>(std::move(x));
  plans[graph] = p;
  return p;
}

GraphInfo Model::info(const std::string& graph) const {
  return impl_->plan(impl_->graphIndex(graph))->info;
}

std::vector<GraphInfo> Model::describe(const std::string& path) {
  HbmFile f(path);
  const size_t peers = coreBaseValues(f.marchName).size();
  std::vector<GraphInfo> out;
  for (uint32_t i = 0; i < f.graphs.size(); ++i) {
    out.push_back(analyze(f, i).info);
    refuseForBoard(f, peers, &out.back());
  }
  return out;
}

// ---------------------------------------------------------------- priority

namespace {
std::string fileDescriptionOf(const HbmFile& f) {
  const int64_t i = f.rootSlot11;
  return i >= 0 && i < (int64_t)f.descriptions.size() ? f.descriptions[i] : std::string();
}
}  // namespace

std::string Model::fileDescription(const std::string& path) { return fileDescriptionOf(HbmFile(path)); }
std::string Model::description() const { return fileDescriptionOf(*impl_->file); }

const char* version() { return BPURT_VERSION; }

uint32_t priorityFromUcp(int ucp) {
  // What libdnn hands libbpu for each UCP priority, observed on the board: 255 -> 2,
  // 254 -> 1, everything below -> 0. The finer UCP levels only order tasks inside UCP's own
  // queue, which this runtime does not have.
  return ucp >= 255 ? 2 : ucp == 254 ? 1 : 0;
}

}  // namespace bpurt
