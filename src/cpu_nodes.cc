// CPU nodes on the kernels of cpu_kernels.h — see cpu_nodes.h.
#include "cpu_nodes.h"

#include <algorithm>

#include "internal.h"

namespace bpurt {
namespace detail {

namespace {

DType dtypeOfTag(uint8_t tag) {
  switch (tag) {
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
    default: return DType::Unknown;
  }
}

bool rangesMeet(const KernelOperand& a, const KernelOperand& b) {
  return a.slot >= 0 && a.slot == b.slot && a.off < b.off + b.span && b.off < a.off + a.span;
}

}  // namespace

bool kernelTakesStoredValues(const std::string& op) {
  return op == "quant::quantize" || op == "quant::dequantize" || op == "native::ScatterND" ||
         op == "native::GatherND" || op == "native::View";
}

bool planKernelNode(const HbmFile& f, Plan& p, uint32_t ni, std::string* why) {
  why->clear();
  const Node& n = f.nodes[ni];
  const std::string op = n.op.substr(0, n.op.find('('));
  if (!cpuKernelKnown(op)) return false;
  const std::string who = op + " (node " + n.name + ")";
  auto fail = [&](const std::string& w) {
    *why = who + " " + w;
    return false;
  };

  size_t outputs = 0;
  for (const auto& v : n.vars) outputs += v.usage == kUseOutput;
  if (outputs < 1) return fail("has no output");

  // Parameters: the output, then the operator's inputs — tensors first, attributes after.
  KernelNode k;
  k.node = ni;
  k.op = op;
  k.operands.outputs = outputs;
  bool attrs = false;
  for (size_t i = 0; i < n.params.size(); ++i) {
    const Variable& v = f.variables[n.params[i]];
    const Type& ty = f.types[v.type];
    const Memspace& m = f.memspaces[v.memspace];
    const bool constant = m.kind == kMsConstant;
    if (ty.tag != kTagTensor) {
      if (i < outputs) return fail("has an output that is not a tensor");
      if (!constant) return fail("takes an attribute that is not a constant");
      Attr a;
      if (ty.unknown) return fail("takes an attribute of a type this reader does not know");
      if (ty.tag == kTagString) {
        a.kind = Attr::kString;
      } else if (ty.tag == kTagArray) {
        a.kind = Attr::kArray;
        a.dtype = ty.elem < f.types.size() ? dtypeOfTag(f.types[ty.elem].tag) : DType::Unknown;
        if (a.dtype == DType::Unknown) return fail("takes an array attribute of an element type it does not know");
      } else {
        a.kind = Attr::kScalar;
        a.dtype = dtypeOfTag(ty.tag);
        if (a.dtype == DType::Unknown) return fail("takes an attribute of a type it does not know");
      }
      a.bytes = v.value;
      k.operands.attrs.push_back(std::move(a));
      attrs = true;
      continue;
    }
    if (attrs) return fail("takes a tensor after an attribute");
    if (ty.unknown || v.unknown) return fail("has an operand with fields this reader does not know");
    if (v.semantic != kSemNormal) return fail("has an image operand");
    TensorDesc t;
    t.dtype = dtypeOfTag(f.elemTag(ty));
    if (t.dtype == DType::Unknown) return fail("has an operand of an element type it does not know");
    if (ty.dims.size() > (size_t)kMaxRank) return fail("has an operand of rank " + std::to_string(ty.dims.size()));
    t.rank = (int)ty.dims.size();
    for (int d = 0; d < t.rank; ++d) {
      if (ty.dims[d] == kDynamic || ty.strides[d] == kDynamic) return fail("has an operand of dynamic shape or stride");
      t.dims[d] = ty.dims[d];
      t.strides[d] = ty.strides[d];
    }
    t.constant = constant;
    KernelOperand w;
    w.off = v.offset;
    w.span = spanOf(t);
    if (constant) {
      if (i < outputs) return fail("writes into the model's constants");
      w.slot = -1;
      if (w.off > f.rodataSize || w.span > f.rodataSize - w.off) return fail("has a constant operand outside the constants");
    } else {
      w.slot = p.slotOf[v.memspace];
      if (w.slot < 0) return fail("has an operand in memory space " + m.name + ", which the graph does not bind");
      const Slot& s = p.slots[w.slot];
      if (s.kind == kMsTemporary) return fail("has an operand in a BPU node's temporary space");
      if (s.image) return fail("has an image operand");
      if (i < outputs && s.kind == kMsInput) return fail("writes into a graph input");
      if (w.off > s.size || w.span > s.size - w.off) return fail("has an operand that extends past its memory space");
    }
    k.operands.tensors.push_back(t);
    k.where.push_back(w);
  }

  // Which operands share bytes. Inputs bound by the caller may share memory with each other
  // but never with an output (Graph checks that when they are bound), and the graph's spaces
  // are disjoint, so only operands in one space can meet.
  const size_t nt = k.operands.tensors.size();
  k.operands.overlap.assign(nt, std::vector<bool>(nt, false));
  k.operands.same.assign(nt, std::vector<bool>(nt, false));
  for (size_t i = 0; i < nt; ++i)
    for (size_t j = 0; j < nt; ++j) {
      const KernelOperand &a = k.where[i], &b = k.where[j];
      const TensorDesc &x = k.operands.tensors[i], &y = k.operands.tensors[j];
      k.operands.overlap[i][j] = rangesMeet(a, b);
      bool same = a.slot == b.slot && a.off == b.off && x.dtype == y.dtype && x.rank == y.rank;
      for (int d = 0; same && d < x.rank; ++d) same = x.dims[d] == y.dims[d] && (x.dims[d] == 1 || x.strides[d] == y.strides[d]);
      k.operands.same[i][j] = same;
    }
  if (!makeCpuKernel(op, k.operands, why)) {
    *why = who + " " + *why;
    return false;
  }

  // Join the region of kernel nodes this one follows directly, or open one.
  Region* r = nullptr;
  if (!p.steps.empty() && !p.steps.back().bpu && !p.regions[p.steps.back().index].kernels.empty()) {
    r = &p.regions[p.steps.back().index];
  } else {
    p.steps.push_back({false, (uint32_t)p.regions.size()});
    p.regions.emplace_back();
    r = &p.regions.back();
  }
  // Cache maintenance: the region drops the CPU's lines over what it reads before its first
  // node runs (the BPU wrote them, or the caller did and cleaned them) and writes back what
  // it wrote after its last. Reading what an earlier node of the region wrote needs nothing.
  for (size_t i = 0; i < nt; ++i) {
    const KernelOperand& w = k.where[i];
    if (w.slot < 0) continue;   // constants: never written by anyone
    if (i < outputs) {
      r->writes.push_back({w.slot, w.off, w.span});
      continue;
    }
    bool produced = false;
    for (const auto& x : r->writes) produced = produced || (x.slot == w.slot && x.off <= w.off && w.off + w.span <= x.off + x.len);
    if (!produced) r->reads.push_back({w.slot, w.off, w.span});
  }
  r->kernels.push_back(std::move(k));
  return true;
}

}  // namespace detail
}  // namespace bpurt
