// Nodes that call code on the SPU, the RISC-V core inside the BPU: which ones can run, and
// the descriptor entries and tables they need (descriptor.h).
//
// What the compiler puts on the SPU so far: Sort and TopK. It writes the operator as C++,
// builds it into one RISC-V shared object per file (section .horizon.spu_elf) and has the
// node's own instructions move the operands into on-chip memory (L1M), call the function and
// take the results back. All of that is inside the node; the host's part is the three
// descriptor entries built here.
#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>

#include "internal.h"

namespace bpurt {
namespace detail {

namespace {
constexpr uint32_t kFeatureSpu = 0x10000;   // the descriptor's first feature word, with SPU calls

// Why the memory SPU calls use is never given back before the process exits.
//
// The firmware links an SPU ELF where it lies the first time a node calls into it, marks the
// copy as linked (in its ELF header) and from then on uses it as it is. Within one process, a
// model loaded, run, released and loaded again (a fresh copy of its SPU code, in memory just
// given back) hung the BPU on the first run after the reload: the task never finished, and only
// ending the process cleared it. Across processes there is no such trouble, even while another
// process keeps the BPU busy (and so powered) throughout: 24 processes running SPU models one
// after another under bpurt, and 8 under the vendor runtime, all gave the right outputs, some
// of them with their copy at the address, and on the physical memory, an earlier one had (and
// on an S600, 6 under bpurt and 4 under the vendor runtime).
// Whatever the firmware remembers ends with the process. Which state that is, is not known, so
// within a process nothing it may remember is ever moved or rewritten here: each SPU ELF, and
// each pair of SPU tables, gets memory of its own once per process and content, and every
// model and graph with the same bytes uses that memory.
struct Kept {
  std::mutex mu;
  std::map<std::vector<uint8_t>, std::unique_ptr<SpuCode>> code;
  std::map<std::vector<uint8_t>, std::unique_ptr<DevMem>> tables;
  uint64_t bytes = 0;
};
Kept& kept() {
  static Kept* k = new Kept;   // never destroyed: the exit handler frees the memory
  return *k;
}
}  // namespace

// One copy of the code for each BPU core, because each core's firmware links the copy it runs
// for that core's own addresses: the base it links at is the copy's host IOVA on that core
// less 1 GiB, and on the S600 the four cores see one block at four different host IOVAs. The
// vendor runtime does the same. Captured on an S600, it places copy k at kImagePad + k * (the
// ELF's length rounded up to a page), points each core's descriptors at that core's copy, and
// a run on core k leaves the other copies untouched. On a one-core board this is the single
// copy it always was.
const SpuCode& spuCodeCopy(const std::vector<uint8_t>& elf) {
  Kept& k = kept();
  std::lock_guard<std::mutex> l(k.mu);
  auto& slot = k.code[elf];
  if (!slot) {
    // As the vendor runtime places them: a block of their own, kImagePad on either side.
    auto s = std::make_unique<SpuCode>();
    s->copies = std::min(coreCount(), kMaxCores);
    s->stride = alignUp(elf.size(), kPage);
    ImageBlock& b = s->block;
    b.len = elf.size();
    b.memOff = kImagePad;
    b.mem = devAlloc(alignUp(s->copies * s->stride + 2 * kImagePad, 64 * 1024), kMemCacheable, "bpurt_spu");   // zero-filled
    for (uint32_t c = 0; c < s->copies; ++c) {
      const uint64_t off = b.memOff + c * s->stride;
      std::memcpy(reinterpret_cast<uint8_t*>(b.mem.va + off), elf.data(), elf.size());
      // Core c is given block address + off: make sure that is where the driver mapped it.
      const uint64_t last = off + b.len - 1;
      if (devIovaOf(b.mem.va + last, c) != b.mem.coreDev[c] + last || hostIovaOf(b.mem.va + last, c) != b.mem.coreHost[c] + last) {
        devFree(b.mem);
        throw Error("the BPU mapping of the SPU code's memory is not linear");
      }
    }
    devClean(b.mem.va, b.mem.size);
    k.bytes += b.mem.size;
    slot = std::move(s);
  }
  return *slot;
}

const DevMem& spuTablesCopy(const std::vector<uint8_t>& vars, const std::vector<uint8_t>& table) {
  if (vars.size() > kPage || table.size() > kPage) throw Error("SPU tables larger than a page");
  std::vector<uint8_t> key(vars);
  key.insert(key.end(), table.begin(), table.end());
  key.push_back((uint8_t)(vars.size() & 0xff));   // where the variable table ends
  key.push_back((uint8_t)(vars.size() >> 8));
  Kept& k = kept();
  std::lock_guard<std::mutex> l(k.mu);
  auto& slot = k.tables[key];
  if (!slot) {
    auto m = std::make_unique<DevMem>(devAlloc(2 * kPage, kMemCacheable, "bpurt_spu_tables"));
    std::memcpy(reinterpret_cast<uint8_t*>(m->va), vars.data(), vars.size());
    std::memcpy(reinterpret_cast<uint8_t*>(m->va + kPage), table.data(), table.size());
    devClean(m->va, m->size);
    k.bytes += m->size;
    slot = std::move(m);
  }
  return *slot;
}

uint64_t spuKeptBytes() {
  Kept& k = kept();
  std::lock_guard<std::mutex> l(k.mu);
  return k.bytes;
}

std::string checkSpuCalls(const HbmFile& f, const Node& n) {
  if (n.spuCalls.empty()) return {};
  const std::string who = "node " + n.name + " calls SPU code";
  if (f.marchName != "nash-m" && f.marchName != "nash-p")
    return who + "; that has only been run from nash-m and nash-p files";
  if (!f.spuElfSize) return who + ", but the file holds none";
  if (n.tasks.size() != 1)
    return who + " from " + std::to_string(n.tasks.size()) + " tasks; only nodes with one task have been run";
  const BpuTask& t = n.tasks[0];
  // Releases that store the task's field 4 count the task's SPU calls there.
  if (t.attrPresent && t.attr != n.spuCalls.size())
    return who + ": its task counts " + std::to_string(t.attr) + " calls, the node lists " + std::to_string(n.spuCalls.size());
  for (size_t i = 0; i < n.spuCalls.size(); ++i) {
    const SpuCall& c = n.spuCalls[i];
    const std::string at = who + " " + c.symbol;
    if (c.unknown) return at + ": the call has fields this reader does not know";
    if (c.dynIndex < 0) return at + ": the file's SPU code has no such function";
    std::vector<uint32_t> io(c.outputs);
    io.insert(io.end(), c.inputs.begin(), c.inputs.end());
    if (c.args.empty() || c.args != io) return at + ": its arguments are not its outputs followed by its inputs";
    // Every file seen has [12] here for a node's first call and [4] for the others, then [4]
    // and nothing; what other values would ask for is not known.
    if (c.f4 != std::vector<uint32_t>{i == 0 ? 12u : 4u} || c.f5 != std::vector<uint32_t>{4u} || !c.f6.empty())
      return at + ": its synchronisation fields are not the ones this module knows";
    for (uint32_t vi : c.args) {
      const Variable& v = f.variables[vi];
      const Memspace& m = f.memspaces[v.memspace];
      const Type& ty = f.types[v.type];
      const std::string arg = at + ": argument " + v.name;
      if (m.location != kLocL1m) return arg + " is not in on-chip memory (L1M), the only place SPU arguments were seen";
      if (v.unknown || m.unknown || ty.tag != kTagTensor || ty.unknown) return arg + " is not a tensor this reader understands";
      if (!spuElemType(f.elemTag(ty))) return arg + " has an element type no SPU call was seen with";
      if (ty.dims.empty()) return arg + " has no dimensions";
      for (size_t k = 0; k < ty.dims.size(); ++k)
        if (ty.dims[k] <= 0 || ty.dims[k] == kDynamic || ty.strides[k] == kDynamic) return arg + " has a dynamic or empty shape";
      if (v.offset > m.size || ty.memSize > m.size - v.offset) return arg + " extends past on-chip memory";
    }
  }
  return {};
}

MemEntry spuCodeEntry(const SpuCode& code, uint32_t core) {
  if (core >= code.copies) throw Error("no copy of the SPU code for BPU core " + std::to_string(core));
  const ImageBlock& b = code.block;
  const uint64_t off = b.memOff + core * code.stride;
  return {b.mem.va + off, b.len, b.mem.coreDev[core] + off, b.mem.coreHost[core] + off};
}

void addSpuEntries(const HbmFile& f, const Node& n, const MemEntry& code, DescriptorSpec* s, SpuParts* sp) {
  SpuSpec& spec = sp->spec;
  spec.calls.clear();
  spec.vars.clear();
  for (const SpuCall& c : n.spuCalls) {
    SpuCallSpec call;
    call.function = (uint32_t)c.dynIndex;
    for (uint32_t vi : c.args) {   // one table entry per argument of every call
      const Variable& v = f.variables[vi];
      const Type& ty = f.types[v.type];
      call.args.push_back((uint32_t)spec.vars.size());
      spec.vars.push_back({v.offset, spuElemType(f.elemTag(ty)), (uint32_t)ty.dims.size()});
    }
    spec.calls.push_back(std::move(call));
  }
  spec.taskAttr = n.tasks[0].attrPresent;
  spec.codeMem = (uint32_t)s->mems.size();
  s->mems.push_back(code);
  spec.varsMem = (uint32_t)s->mems.size();
  sp->vars = buildSpuVariables(spec);
  s->mems.push_back({0, sp->vars.size(), 0, 0});   // placed by the caller
  sp->table = buildSpuTable(spec);
  sp->varsMem = spec.varsMem;
  sp->tableMem = (uint32_t)s->mems.size();
  s->mems.push_back({0, sp->table.size(), 0, 0});   // placed by the caller
  s->spuTable = (int32_t)sp->tableMem;
  s->features[0] |= kFeatureSpu;
}

}  // namespace detail
}  // namespace bpurt
