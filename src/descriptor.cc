// Task descriptor builder — see descriptor.h.
#include "descriptor.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

#include "bpurt/runtime.h"

namespace bpurt {
namespace detail {

namespace {

// A FlatBuffers builder: the buffer grows toward lower addresses, positions are counted
// from the end ("reverse" positions), identical vtables are written once. The order in
// which fields and objects are added decides the bytes, so callers below add them in
// exactly the order that reproduces the reference layout.
class Builder {
 public:
  Builder() : buf_(4096), head_(4096) {}

  size_t used() const { return buf_.size() - head_; }

  void start() {
    fields_.clear();
    tableStart_ = used();
  }
  template <class T>
  size_t add(int slot, T v) {
    const size_t p = push(v);
    fields_.push_back({uint16_t(4 + 2 * slot), p});
    return p;
  }
  size_t addOffset(int slot, size_t target) {
    const size_t p = pushOffset(target);
    fields_.push_back({uint16_t(4 + 2 * slot), p});
    return p;
  }
  // A struct stored in the table: its bytes as they are, at its alignment.
  size_t addStruct(int slot, const uint8_t* bytes, size_t n, size_t alignment) {
    align(n, alignment);
    makeSpace(n);
    std::memcpy(&buf_[head_], bytes, n);
    fields_.push_back({uint16_t(4 + 2 * slot), used()});
    return used();
  }
  size_t end() {
    const size_t obj = push<uint32_t>(0xF0F0F0F0u);   // the vtable offset, patched below
    uint16_t vtLen = 4;
    for (const auto& f : fields_) vtLen = std::max<uint16_t>(vtLen, uint16_t(f.first + 2));
    std::vector<uint8_t> vt(vtLen, 0);
    put<uint16_t>(vt.data(), vtLen);
    put<uint16_t>(vt.data() + 2, uint16_t(obj - tableStart_));
    for (const auto& f : fields_) put<uint16_t>(vt.data() + f.first, uint16_t(obj - f.second));
    size_t found = 0;
    for (size_t rp : vtables_) {
      const size_t a = buf_.size() - rp;
      if (a + vtLen <= buf_.size() && std::memcmp(&buf_[a], vt.data(), vtLen) == 0) {
        found = rp;
        break;
      }
    }
    if (!found) {
      makeSpace(vtLen);
      std::memcpy(&buf_[head_], vt.data(), vtLen);
      found = used();
      vtables_.push_back(found);
    }
    put<int32_t>(&buf_[buf_.size() - obj], int32_t(found - obj));
    fields_.clear();
    return obj;
  }

  size_t vectorOffsets(const std::vector<size_t>& targets) {
    const size_t n = targets.size();
    align(4 * n, 4);
    makeSpace(4 * n);
    const size_t base = used();
    for (size_t i = 0; i < n; ++i) put<uint32_t>(&buf_[head_ + 4 * i], uint32_t(base - 4 * i - targets[i]));
    return push<uint32_t>(uint32_t(n));
  }
  // `alignment`: of the values (the vendor writes one list 8-byte aligned).
  size_t vectorU32(const std::vector<uint32_t>& values, size_t alignment = 4) {
    const size_t n = values.size();
    align(4 * n, 4);
    align(4 * n, alignment);
    makeSpace(4 * n);
    if (n) std::memcpy(&buf_[head_], values.data(), 4 * n);
    return push<uint32_t>(uint32_t(n));
  }
  size_t string(const std::string& s) {
    align(s.size() + 1, 4);
    makeSpace(1);   // the NUL
    makeSpace(s.size());
    if (!s.empty()) std::memcpy(&buf_[head_], s.data(), s.size());
    return push<uint32_t>(uint32_t(s.size()));
  }
  std::vector<uint8_t> finish(size_t root) {
    vtables_.clear();
    align(4, minAlign_);
    pushOffset(root);
    return std::vector<uint8_t>(buf_.begin() + (ptrdiff_t)head_, buf_.end());
  }

 private:
  template <class T>
  static void put(uint8_t* p, T v) { std::memcpy(p, &v, sizeof v); }

  void makeSpace(size_t n) {
    while (head_ < n) {   // double, keeping the written bytes at the end
      const size_t old = buf_.size();
      std::vector<uint8_t> nb(old * 2, 0);
      std::memcpy(nb.data() + old, buf_.data(), old);
      buf_.swap(nb);
      head_ += old;
    }
    head_ -= n;   // new bytes are still zero: space below head is never written before this
  }
  void align(size_t len, size_t a) {
    if (a > minAlign_) minAlign_ = a;
    makeSpace((a - (used() + len) % a) % a);
  }
  template <class T>
  size_t push(T v) {
    align(sizeof v, sizeof v);
    makeSpace(sizeof v);
    put<T>(&buf_[head_], v);
    return used();
  }
  size_t pushOffset(size_t target) {
    align(4, 4);
    makeSpace(4);
    put<uint32_t>(&buf_[head_], uint32_t(used() - target));
    return used();
  }

  std::vector<uint8_t> buf_;
  size_t head_;
  size_t minAlign_ = 1;
  size_t tableStart_ = 0;
  std::vector<size_t> vtables_;
  std::vector<std::pair<uint16_t, size_t>> fields_;
};

constexpr uint32_t kSmmuHost = 4;   // Addr kind: 0 = device IOVA (the default, so not written), 4 = host

struct RevPos {
  size_t va, dev, host, addrDev, addrHost, size;
};

std::vector<uint8_t> buildBasic(const DescriptorSpec& s, std::vector<RevPos>* rp) {
  Builder b;
  std::vector<size_t> memOff;
  rp->resize(s.mems.size());
  for (size_t i = 0; i < s.mems.size(); ++i) {
    const MemEntry& m = s.mems[i];
    RevPos& r = (*rp)[i];
    b.start();
    r.addrDev = b.add<uint64_t>(1, m.dev);
    const size_t a0 = b.end();
    b.start();
    r.addrHost = b.add<uint64_t>(1, m.host);
    b.add<uint32_t>(0, kSmmuHost);
    const size_t a4 = b.end();
    const size_t v = b.vectorOffsets({a0, a4});
    b.start();
    r.host = b.add<uint64_t>(6, m.host);
    r.dev = b.add<uint64_t>(5, m.dev);
    r.size = b.add<uint64_t>(1, m.size);
    r.va = b.add<uint64_t>(0, m.va);
    b.addOffset(3, v);
    memOff.push_back(b.end());
  }
  const size_t mv = b.vectorOffsets(memOff);
  b.start();
  b.add<uint32_t>(4, s.coreIndex);
  b.add<uint64_t>(2, s.estTimeNs);
  b.addOffset(0, mv);
  b.add<uint8_t>(3, 1);   // addresses already filled in: no pre-submit callback needed
  return b.finish(b.end());
}

// `valuePos`: where a non-zero constant's value went (reverse position), else 0.
size_t gpr(Builder& b, const GprSpec& g, size_t* valuePos) {
  *valuePos = 0;
  b.start();
  if (g.memory) {
    if (g.value) b.add<uint64_t>(1, g.value);
    if (g.index) b.add<uint32_t>(0, g.index);
  } else if (g.value) {
    *valuePos = b.add<uint64_t>(0, g.value);
  }
  const size_t v = b.end();
  b.start();
  b.addOffset(2, v);
  b.add<uint16_t>(0, g.reg);
  b.add<uint8_t>(1, g.memory ? 1 : 2);
  return b.end();
}

size_t funcCall(Builder& b, const FuncCallSpec& fc, std::vector<size_t>* coreBase, std::vector<size_t>* valuePos) {
  b.start();
  if (fc.instrOffset) b.add<uint64_t>(1, fc.instrOffset);
  if (fc.instrMem) b.add<uint32_t>(0, fc.instrMem);
  const size_t ins = b.end();
  std::vector<size_t> gprs;
  valuePos->assign(fc.gprs.size(), 0);
  for (size_t k = 0; k < fc.gprs.size(); ++k) {
    const GprSpec& g = fc.gprs[k];
    const size_t t = gpr(b, g, &(*valuePos)[k]);
    gprs.push_back(t);
    for (uint16_t r : fc.coreBaseRegs)
      if (r == g.reg) {
        b.start();
        b.addOffset(0, t);
        coreBase->push_back(b.end());
        break;
      }
  }
  size_t attr = 0;
  if (fc.attr) {
    b.start();
    if (fc.attrValue) b.add<uint32_t>(0, fc.attrValue);
    attr = b.end();
  }
  const size_t gv = b.vectorOffsets(gprs);
  const size_t v4 = b.vectorU32({});
  const size_t v5 = b.vectorU32({});
  b.start();
  if (fc.attr) b.addOffset(6, attr);
  b.addOffset(5, v5);
  b.addOffset(4, v4);
  b.addOffset(2, ins);
  b.addOffset(0, gv);
  b.add<uint8_t>(1, 1);
  return b.end();
}

std::vector<uint8_t> buildDetail(const DescriptorSpec& s, std::vector<std::vector<size_t>>* valuePos) {
  Builder b;
  std::vector<size_t> coreBase, fcs;
  valuePos->resize(s.funccalls.size());
  for (size_t k = 0; k < s.funccalls.size(); ++k) fcs.push_back(funcCall(b, s.funccalls[k], &coreBase, &(*valuePos)[k]));
  // the task entry carries its own copy of the function-call list
  const size_t iv = b.vectorOffsets(fcs);
  b.start();
  b.addOffset(0, iv);
  const size_t inner = b.end();
  b.start();
  b.addOffset(1, inner);
  b.add<uint8_t>(0, 1);
  const size_t te = b.end();
  const size_t tev = b.vectorOffsets({te});
  b.start();
  b.add<uint64_t>(2, s.timeNs);
  b.add<uint64_t>(1, s.uid);
  b.add<uint32_t>(0, s.pid);
  const size_t dbg = b.end();
  size_t spu = 0;
  if (s.spuTable >= 0) {
    b.start();
    if (s.spuTable) b.add<uint32_t>(0, (uint32_t)s.spuTable);
    spu = b.end();
  }
  const size_t nm = b.string(s.name);
  b.start();
  b.add<uint8_t>(0, 1);
  const size_t f8 = b.end();
  b.start();
  b.add<uint64_t>(7, s.objId);
  b.addOffset(8, f8);
  b.addOffset(6, dbg);
  if (spu) b.addOffset(5, spu);
  b.addOffset(4, nm);
  b.addOffset(0, tev);
  const size_t task = b.end();
  // the root's own function-call list
  const size_t iv2 = b.vectorOffsets(fcs);
  b.start();
  b.addOffset(0, iv2);
  const size_t inner2 = b.end();
  const size_t tv = b.vectorOffsets({task});
  // Six empty vectors nothing refers to, then the feature words, 8-byte aligned. (Read as
  // "seven empty vectors" this matched every single-core descriptor captured on the S100P,
  // where the alignment always came to 4 bytes; the S600's multi-core ones tell the two apart.)
  for (int i = 0; i < 6; ++i) b.vectorU32({});
  const size_t fv = b.vectorU32(std::vector<uint32_t>(s.features.begin(), s.features.end()), 8);
  b.start();
  b.addOffset(0, fv);
  const size_t feat = b.end();
  size_t cb = 0;
  if (!coreBase.empty()) {
    const size_t cv = b.vectorOffsets(coreBase);
    b.start();
    b.addOffset(1, cv);
    cb = b.end();
  }
  b.start();
  if (cb) b.addOffset(5, cb);
  b.addOffset(3, feat);
  b.addOffset(2, tv);
  b.addOffset(1, inner2);
  b.add<uint8_t>(0, 1);
  return b.finish(b.end());
}

std::vector<uint8_t> buildHeader(uint64_t basicReal, uint64_t detailReal, uint64_t* total) {
  const uint64_t hsz = 0x80, bOff = hsz, bSz = basicReal + 8, dOff = bOff + bSz;
  const uint64_t dSz = detailReal + 0x18, crcOff = dOff + detailReal, totOff = crcOff + 8;
  *total = 8 + dOff + dSz;
  Builder b;
  b.start();
  b.add<uint64_t>(1, bSz);
  b.add<uint64_t>(0, bOff);
  b.add<uint32_t>(4, uint32_t(basicReal));
  const size_t bi = b.end();
  b.start();
  b.add<uint64_t>(1, dSz);
  b.add<uint64_t>(0, dOff);
  b.add<uint32_t>(4, uint32_t(detailReal));
  const size_t di = b.end();
  b.start();
  b.add<uint64_t>(3, *total);
  b.add<uint32_t>(5, uint32_t(crcOff));
  b.add<uint32_t>(4, uint32_t(totOff));
  b.addOffset(1, di);
  b.addOffset(0, bi);
  return b.finish(b.end());
}

uint32_t crcTable(int i) {
  static const auto table = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t n = 0; n < 256; ++n) {
      uint32_t c = n;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? (c >> 1) ^ 0x82F63B78u : c >> 1;   // Castagnoli
      t[n] = c;
    }
    return t;
  }();
  return table[i];
}

}  // namespace

uint32_t crc32c(const uint8_t* data, size_t n) {
  uint32_t c = 0xffffffffu;
  for (size_t i = 0; i < n; ++i) c = crcTable((c ^ data[i]) & 0xff) ^ (c >> 8);
  return c ^ 0xffffffffu;
}

Descriptor buildDescriptor(const DescriptorSpec& s) {
  std::vector<RevPos> rp;
  const std::vector<uint8_t> basic = buildBasic(s, &rp);
  std::vector<std::vector<size_t>> cp;
  const std::vector<uint8_t> detail = buildDetail(s, &cp);
  uint64_t total = 0;
  const std::vector<uint8_t> hdr = buildHeader(basic.size(), detail.size(), &total);
  if (hdr.size() != 0x80 || basic.size() % 8) throw Error("descriptor layout: unexpected header or basic size");
  const uint64_t bOff = 0x80, bSz = basic.size() + 8, dOff = bOff + bSz, crcOff = dOff + detail.size();
  Descriptor d;
  d.bytes.assign(total, 0);
  uint8_t* o = d.bytes.data();
  const uint64_t hlen = hdr.size();
  std::memcpy(o, &hlen, 8);
  std::memcpy(o + 8, hdr.data(), hdr.size());
  std::memcpy(o + 8 + bOff, basic.data(), basic.size());
  std::memcpy(o + 8 + bOff + bSz - 8, "BASICEND", 8);
  std::memcpy(o + 8 + dOff, detail.data(), detail.size());
  const uint32_t crc = crc32c(hdr.data(), hdr.size());
  std::memcpy(o + 8 + crcOff, &crc, 4);
  std::memcpy(o + 8 + crcOff + 8, &total, 8);
  std::memcpy(o + total - 8, "HBFW_END", 8);
  // reverse positions inside the basic FlatBuffer -> offsets in the whole descriptor
  const auto fwd = [&](size_t p) { return uint32_t(8 + bOff + basic.size() - p); };
  d.pos.resize(rp.size());
  for (size_t i = 0; i < rp.size(); ++i)
    d.pos[i] = {fwd(rp[i].va), fwd(rp[i].dev), fwd(rp[i].host), fwd(rp[i].addrDev), fwd(rp[i].addrHost), fwd(rp[i].size)};
  const auto fwdDetail = [&](size_t p) { return p ? uint32_t(8 + dOff + detail.size() - p) : 0u; };
  d.constPos.resize(cp.size());
  for (size_t i = 0; i < cp.size(); ++i)
    for (size_t p : cp[i]) d.constPos[i].push_back(fwdDetail(p));
  return d;
}

void patchU64(uint8_t* desc, uint32_t pos, uint64_t value) { std::memcpy(desc + pos, &value, 8); }

// ---------------------------------------------------------------- SPU tables

uint32_t spuElemType(uint8_t tag) {
  // (semantic << 24) | (bytes << 16) | (signedness << 8) | index, as in the toolchain's public
  // SPU header. Only the types seen in files are mapped; the others are refused upstream.
  switch (tag) {
    case 2: return 0x10102;    // s8
    case 3: return 0x20103;    // s16
    case 11: return 0x20002;   // f16
    case 12: return 0x40003;   // f32
    default: return 0;
  }
}

std::vector<uint8_t> buildSpuVariables(const SpuSpec& s) {
  // Per variable: u32 memory kind (0 = L1M), u64 data pointer (written by the firmware), u32
  // element type, u64 shape and stride pointers (none: the functions know their shapes), u64
  // rank; padded to 64 bytes.
  std::vector<uint8_t> out(s.vars.size() * kSpuVarBytes, 0);
  for (size_t i = 0; i < s.vars.size(); ++i) {
    uint8_t* e = out.data() + i * kSpuVarBytes;
    const uint64_t rank = s.vars[i].rank;
    std::memcpy(e + 0x10, &s.vars[i].dtype, 4);
    std::memcpy(e + 0x28, &rank, 8);
  }
  return out;
}

std::vector<uint8_t> buildSpuTable(const SpuSpec& s) {
  // root = {f0 -> {f0 u32 pid, f2 u64 uid, f3 u64 seconds}, f1 -> [call], f2 -> variables,
  //         f3 struct {u32 memory entry, u64 offset} of the ELF}
  // call = {f0 u32 function, f1 -> [u32 argument], f2 -> [{f0 -> sync}] before,
  //         f3 -> [{f0 -> sync}] after},
  // sync = {f0 u8 buffer counter, f1 u16 count to wait for, f2 u8 0 wait / 1 notify, f3 u8 (SpuSyncSpec)}
  // variables = {f0 struct {u32 memory entry, u64 offset} of the variable table,
  //              f1 -> [{f0 u64 entry offset, f1 -> [{f0 u8 1 (L1M), f1 u64 field offset 8
  //              (the data pointer), f2 u64 offset in L1M}]}]}
  auto memRef = [](uint32_t entry) {
    std::array<uint8_t, 16> r{};
    std::memcpy(r.data(), &entry, 4);
    return r;
  };
  Builder b;
  b.start();
  b.add<uint64_t>(3, s.timeS);
  b.add<uint64_t>(2, s.uid);
  b.add<uint32_t>(0, s.pid);
  const size_t dbg = b.end();
  // Each sync record and the table around it, then the vector of those (one entry each in
  // every file seen).
  auto syncs = [&b](const std::vector<SpuSyncSpec>& list) {
    std::vector<size_t> wraps;
    for (const SpuSyncSpec& y : list) {
      b.start();
      if (y.value) b.add<uint16_t>(1, y.value);
      if (y.extra) b.add<uint8_t>(3, y.extra);
      if (y.notify) b.add<uint8_t>(2, 1);
      if (y.counter) b.add<uint8_t>(0, y.counter);
      const size_t rec = b.end();
      b.start();
      b.addOffset(0, rec);
      wraps.push_back(b.end());
    }
    return b.vectorOffsets(wraps);
  };
  std::vector<size_t> calls;
  for (const SpuCallSpec& c : s.calls) {
    const size_t args = b.vectorU32(c.args);
    const size_t pre = syncs(c.pre);
    const size_t post = syncs(c.post);
    b.start();
    b.addOffset(3, post);
    b.addOffset(2, pre);
    b.addOffset(1, args);
    if (c.function) b.add<uint32_t>(0, c.function);
    calls.push_back(b.end());
  }
  const size_t callVec = b.vectorOffsets(calls);
  std::vector<size_t> vars;
  for (size_t i = 0; i < s.vars.size(); ++i) {
    b.start();
    if (s.vars[i].l1mOffset) b.add<uint64_t>(2, s.vars[i].l1mOffset);
    b.add<uint64_t>(1, 8);
    b.add<uint8_t>(0, 1);
    const size_t patches = b.vectorOffsets({b.end()});
    b.start();
    if (i) b.add<uint64_t>(0, i * kSpuVarBytes);
    b.addOffset(1, patches);
    vars.push_back(b.end());
  }
  const size_t varVec = b.vectorOffsets(vars);
  const auto vm = memRef(s.varsMem), cm = memRef(s.codeMem);
  b.start();
  b.addOffset(1, varVec);
  b.addStruct(0, vm.data(), vm.size(), 8);
  const size_t varTable = b.end();
  b.start();
  b.addStruct(3, cm.data(), cm.size(), 8);
  b.addOffset(2, varTable);
  b.addOffset(1, callVec);
  b.addOffset(0, dbg);
  return b.finish(b.end());
}

void patchMemEntry(uint8_t* desc, const MemFieldPos& p, uint64_t va, uint64_t dev, uint64_t host) {
  std::memcpy(desc + p.va, &va, 8);
  std::memcpy(desc + p.dev, &dev, 8);
  std::memcpy(desc + p.host, &host, 8);
  std::memcpy(desc + p.addrDev, &dev, 8);
  std::memcpy(desc + p.addrHost, &host, 8);
}

}  // namespace detail
}  // namespace bpurt
