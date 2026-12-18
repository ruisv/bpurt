// bpurt_desc_dump — write the task descriptors bpurt builds for a graph, with made-up
// addresses, so they can be compared byte for byte with another implementation of the
// format. Needs no BPU: it only parses the file and builds.
//
//   bpurt_desc_dump <model.hbm> <graph> <out dir> [--strides I=S0,S1,...]... [--like FILE [--node K]]
//   bpurt_desc_dump <model.hbm> <graph> --against FILE...
//
// Addresses: the file's byte 0 sits at CPU address kFile; memory space i at kSpace + i *
// kSpaceStep; every device IOVA is its CPU address + kDev, every host IOVA + kHost. Fixed
// pid 4242, uid 1000, timestamp 123456789, object id 0x1000 + node index. A node compiled
// for several cores gives one descriptor per core (files <graph>.<node>.<core>.bin), its
// peers at the addresses the S600 uses for hardware cores 0..3.
//
// --strides I=...  image input I (index or name) described with these strides, outermost
//                  first (see Graph::setInputStrides); the others keep their tightest ones.
// --like FILE      a descriptor another runtime handed the driver for BPU node K (default 0):
//                  that node is built for the core FILE names, with the addresses, process
//                  id, time stamp and object id FILE carries instead of the made-up ones, and
//                  compared with it.
// --against FILE...  every FILE such a descriptor, matched to its node by name; nothing is
//                  written. For checking many captured descriptors at once.
//
// A node that calls SPU code also has a variable table and an SPU table (src/descriptor.h):
// they are written next to its descriptor (<graph>.<node>.spuvars.bin, .spu.bin). A captured
// descriptor FILE named *.desc.bin may come with the tables the other runtime built for it,
// *.vars.bin and *.spufb.bin; those are then compared too, with the process id, user id and
// time stamp the captured SPU table carries.
//
// Every descriptor is also built the way a Graph does it — blank at the tightest strides,
// then addresses, plane sizes and stride registers rewritten in place — and must come out
// the same as building it directly. Exit status: 0 when every comparison holds.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "internal.h"

using namespace bpurt;
using namespace bpurt::detail;

namespace {
constexpr uint64_t kFile = 0x1000000000ull, kSpace = 0x4000000000ull, kSpaceStep = 0x10000000ull;
constexpr uint64_t kDev = 0x700000000ull, kHost = 0x300000000ull;

template <class T>
T rd(const std::vector<uint8_t>& b, size_t o) {
  if (o + sizeof(T) > b.size()) throw Error("captured descriptor: read out of range");
  T v;
  std::memcpy(&v, b.data() + o, sizeof v);
  return v;
}

// Just enough of a FlatBuffers reader for a captured descriptor (layout in descriptor.h).
struct Table {
  const std::vector<uint8_t>* b;
  size_t t;
  size_t field(int i) const {
    const size_t vt = t - (size_t)rd<int32_t>(*b, t);
    if (4 + 2 * (size_t)i >= rd<uint16_t>(*b, vt)) return 0;
    const uint16_t o = rd<uint16_t>(*b, vt + 4 + 2 * (size_t)i);
    return o ? t + o : 0;
  }
  uint64_t u64(int i) const { const size_t p = field(i); return p ? rd<uint64_t>(*b, p) : 0; }
  uint32_t u32(int i) const { const size_t p = field(i); return p ? rd<uint32_t>(*b, p) : 0; }
  Table sub(int i) const {
    const size_t p = field(i);
    if (!p) throw Error("captured descriptor: missing table");
    return {b, p + rd<uint32_t>(*b, p)};
  }
  std::string str(int i) const {
    const size_t p = field(i);
    if (!p) return {};
    const size_t v = p + rd<uint32_t>(*b, p);
    const uint32_t n = rd<uint32_t>(*b, v);
    if (v + 4 + n > b->size()) throw Error("captured descriptor: string out of range");
    return std::string(reinterpret_cast<const char*>(b->data() + v + 4), n);
  }
  std::vector<Table> vec(int i) const {
    const size_t p = field(i);
    std::vector<Table> out;
    if (!p) return out;
    const size_t v = p + rd<uint32_t>(*b, p);
    for (uint32_t k = 0, n = rd<uint32_t>(*b, v); k < n; ++k) {
      const size_t e = v + 4 + 4 * (size_t)k;
      out.push_back({b, e + rd<uint32_t>(*b, e)});
    }
    return out;
  }
};

struct Captured {
  std::vector<uint8_t> bytes;
  std::vector<MemEntry> mems;
  uint32_t pid = 0, core = 0;
  uint64_t uid = 0, timeNs = 0, objId = 0;
  std::string name;   // the node's
  std::vector<uint8_t> spuVars, spuTable;   // the SPU tables, when given (see the top)
  uint32_t spuPid = 0;
  uint64_t spuUid = 0, spuTimeS = 0;
};

std::vector<uint8_t> readAll(const std::string& path, bool must = true) {
  std::vector<uint8_t> b;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    if (must) throw Error("cannot read " + path);
    return b;
  }
  std::fseek(f, 0, SEEK_END);
  b.resize((size_t)std::ftell(f));
  std::fseek(f, 0, SEEK_SET);
  const size_t got = std::fread(b.data(), 1, b.size(), f);
  std::fclose(f);
  if (got != b.size()) throw Error("short read of " + path);
  return b;
}

Captured readCapture(const std::string& path) {
  Captured c;
  c.bytes = readAll(path);
  const std::string tag = ".desc.bin";
  if (path.size() > tag.size() && path.compare(path.size() - tag.size(), tag.size(), tag) == 0) {
    const std::string stem = path.substr(0, path.size() - tag.size());
    c.spuVars = readAll(stem + ".vars.bin", false);
    c.spuTable = readAll(stem + ".spufb.bin", false);
    if (!c.spuTable.empty()) {
      const Table r{&c.spuTable, rd<uint32_t>(c.spuTable, 0)};
      const Table dbg = r.sub(0);
      c.spuPid = dbg.u32(0);
      c.spuUid = dbg.u64(2);
      c.spuTimeS = dbg.u64(3);
    }
  }
  // header, then the basic part (memory list) and the detail part, each a FlatBuffer
  std::vector<uint8_t> h(c.bytes.begin() + 8, c.bytes.begin() + 8 + (ptrdiff_t)rd<uint64_t>(c.bytes, 0));
  const Table hr{&h, rd<uint32_t>(h, 0)};
  const uint64_t total = hr.u64(3);
  if (total > c.bytes.size()) throw Error(path + ": shorter than the descriptor it holds");
  c.bytes.resize(total);
  auto part = [&](int i) {
    const Table ti = hr.sub(i);
    const size_t off = 8 + ti.u64(0);
    return std::vector<uint8_t>(c.bytes.begin() + (ptrdiff_t)off, c.bytes.begin() + (ptrdiff_t)(off + ti.u32(4)));
  };
  const std::vector<uint8_t> basic = part(0), detail = part(1);
  const Table br{&basic, rd<uint32_t>(basic, 0)};
  for (const Table& m : br.vec(0)) c.mems.push_back({m.u64(0), m.u64(1), m.u64(5), m.u64(6)});
  c.core = br.u32(4);
  const Table dr{&detail, rd<uint32_t>(detail, 0)};
  const auto tasks = dr.vec(2);
  if (tasks.empty()) throw Error(path + ": no task entry");
  const Table dbg = tasks[0].sub(6);
  c.pid = dbg.u32(0);
  c.uid = dbg.u64(1);
  c.timeNs = dbg.u64(2);
  c.objId = tasks[0].u64(7);
  c.name = tasks[0].str(4);
  return c;
}

std::vector<int64_t> parseList(const std::string& s) {
  std::vector<int64_t> v;
  size_t p = 0;
  while (p < s.size()) {
    size_t q = s.find(',', p);
    if (q == std::string::npos) q = s.size();
    v.push_back(std::stoll(s.substr(p, q - p)));
    p = q + 1;
  }
  return v;
}

// The S600's peers (hardware index = core index there).
std::vector<uint64_t> s600CoreBase() { return {0x2800000, 0x2900000, 0x2a00000, 0x2b00000}; }

// The whole file in one block whose byte 0 is at va / dev / host on every core.
ImageMap fileAt(const HbmFile& f, uint64_t va, uint64_t dev, uint64_t host) {
  ImageMap m;
  ImageBlock b;
  b.fileOff = 0;
  b.len = f.fileSize;
  b.memOff = 0;
  b.mem.va = va;
  for (uint32_t c = 0; c < kMaxCores; ++c) {
    b.mem.coreDev[c] = dev;
    b.mem.coreHost[c] = host;
  }
  m.blocks.push_back(b);
  return m;
}

// Where the file sat for a captured descriptor of node k on core c: its first memory entry
// is the first function call's instructions.
ImageMap fileOf(const HbmFile& f, const Plan& p, size_t k, uint32_t c, const Captured& cap) {
  const Node& n = f.nodes[p.bpuNodes[k]];
  const uint32_t fn = p.bpuCores[k] == 1 ? 0 : c;   // a one-core node's functions are core 0's, wherever it runs
  const BpuTask* t = nullptr;
  for (const auto& x : n.tasks)
    if (x.core == fn && !t) t = &x;
  if (cap.mems.empty() || !t) throw Error("capture or node without memory entries for core " + std::to_string(c));
  const uint64_t at = t->instrFileOffset;
  return fileAt(f, cap.mems[0].va - at, cap.mems[0].dev - at, cap.mems[0].host - at);
}

// The 4 bytes between the crc and the total size at the end of a descriptor are padding: the
// vendor runtime does not write them, and its descriptors carry whatever its memory held there
// (zeros when fresh, else e.g. the end of an earlier descriptor). Not compared.
std::vector<uint8_t> withOurPadding(const std::vector<uint8_t>& ours, std::vector<uint8_t> theirs) {
  if (ours.size() == theirs.size() && ours.size() >= 24)
    std::memcpy(theirs.data() + theirs.size() - 20, ours.data() + ours.size() - 20, 4);
  return theirs;
}

bool sameBytes(const std::vector<uint8_t>& ours, const std::vector<uint8_t>& theirs, const std::string& what) {
  size_t first = SIZE_MAX;
  for (size_t i = 0; i < std::min(ours.size(), theirs.size()) && first == SIZE_MAX; ++i)
    if (ours[i] != theirs[i]) first = i;
  const bool same = ours == theirs;
  if (same) std::printf("%s, %zu bytes: byte-identical\n", what.c_str(), ours.size());
  else std::printf("%s: DIFFERS: %zu bytes vs %zu, first difference at %#zx\n", what.c_str(), ours.size(), theirs.size(),
                   first == SIZE_MAX ? std::min(ours.size(), theirs.size()) : first);
  return same;
}

// Build node k for the capture's core with the capture's run-time values; compare.
bool sameAsCapture(const HbmFile& f, const Plan& p, size_t k, const Captured& cap, const std::string& what) {
  std::vector<std::pair<int32_t, uint32_t>> uses;
  std::vector<StrideRegUse> sr;
  const bool spu = !f.nodes[p.bpuNodes[k]].spuCalls.empty();
  // The copy of the SPU ELF, the third last entry of the captured descriptor: entered the way
  // a Graph enters it (spuCodeEntry), from a block of per-core copies placed so that this
  // core's copy is where the capture has it. The capture's CPU address is taken as copy 0's.
  MemEntry code;
  if (spu && cap.mems.size() >= 3) {
    const MemEntry& at = cap.mems[cap.mems.size() - 3];
    SpuCode blk;
    blk.copies = kMaxCores;
    blk.stride = alignUp(f.spuElfSize, kPage);
    blk.block.len = f.spuElfSize;
    blk.block.memOff = kImagePad;
    blk.block.mem.va = at.va - kImagePad;
    const uint64_t off = kImagePad + cap.core * blk.stride;
    blk.block.mem.coreDev[cap.core] = at.dev - off;
    blk.block.mem.coreHost[cap.core] = at.host - off;
    code = spuCodeEntry(blk, cap.core);
  }
  SpuParts sp;
  sp.spec.pid = cap.spuPid;
  sp.spec.uid = cap.spuUid;
  sp.spec.timeS = cap.spuTimeS;
  DescriptorSpec s = nodeDescriptorSpec(f, p, k, cap.core, fileOf(f, p, k, cap.core, cap), s600CoreBase(), &uses, &sr,
                                        spu ? &code : nullptr, &sp);
  s.pid = cap.pid;
  s.uid = cap.uid;
  s.timeNs = cap.timeNs;
  s.objId = cap.objId;
  for (const auto& u : uses) {
    if (u.second >= cap.mems.size()) throw Error(what + ": the capture has fewer memory entries");
    s.mems[u.second] = cap.mems[u.second];
  }
  if (spu) {
    if (s.mems.size() != cap.mems.size()) throw Error(what + ": the capture has another number of memory entries");
    for (uint32_t e : {sp.varsMem, sp.tableMem}) {
      s.mems[e].va = cap.mems[e].va;
      s.mems[e].dev = cap.mems[e].dev;
      s.mems[e].host = cap.mems[e].host;
    }
  }
  const Descriptor d = buildDescriptor(s);
  char head[64];
  std::snprintf(head, sizeof head, ": node %zu core %u", k, cap.core);
  bool same = sameBytes(d.bytes, withOurPadding(d.bytes, cap.bytes), what + head);
  if (spu && !cap.spuVars.empty()) same = sameBytes(sp.vars, cap.spuVars, what + head + " SPU variables") && same;
  if (spu && !cap.spuTable.empty()) same = sameBytes(sp.table, cap.spuTable, what + head + " SPU table") && same;
  return same;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: bpurt_desc_dump <model.hbm> <graph> <out dir> [--strides I=S0,S1,...]... [--like FILE [--node K]]\n"
                         "       bpurt_desc_dump <model.hbm> <graph> --against FILE...\n");
    return 2;
  }
  try {
    HbmFile f(argv[1]);
    uint32_t gi = UINT32_MAX;
    for (uint32_t i = 0; i < f.graphs.size(); ++i)
      if (f.graphs[i].name == argv[2]) gi = i;
    if (gi == UINT32_MAX) throw Error(std::string("no graph ") + argv[2]);
    const Plan p = analyze(f, gi);
    for (const auto& u : p.info.unsupported) std::printf("note: unsupported here: %s\n", u.c_str());
    if (std::string(argv[3]) == "--against") {
      int same = 0, total = 0;
      for (int a = 4; a < argc; ++a) {
        const Captured cap = readCapture(argv[a]);
        size_t k = SIZE_MAX;
        for (size_t i = 0; i < p.bpuNodes.size(); ++i)
          if (f.nodes[p.bpuNodes[i]].name == cap.name) k = i;
        if (k == SIZE_MAX) {
          std::printf("%s: node %s is not a BPU node of this graph\n", argv[a], cap.name.c_str());
          continue;
        }
        same += sameAsCapture(f, p, k, cap, argv[a]);
        ++total;
      }
      std::printf("%d of %d captured descriptors identical to ours\n", same, total);
      return same == total ? 0 : 1;
    }

    // the strides each image input is described with, and the bytes its plane then spans
    std::vector<std::vector<int64_t>> strides;
    std::vector<uint64_t> planeBytes;
    for (const auto& im : p.images) {
      strides.push_back(im.tightest);
      planeBytes.push_back(p.slots[im.slot].size);
    }
    std::string like;
    size_t likeNode = 0;
    for (int a = 4; a < argc; ++a) {
      const std::string s = argv[a];
      if (s == "--like" && a + 1 < argc) {
        like = argv[++a];
      } else if (s == "--node" && a + 1 < argc) {
        likeNode = (size_t)std::stoul(argv[++a]);
      } else if (s == "--strides" && a + 1 < argc) {
        const std::string v = argv[++a];
        const size_t eq = v.find('=');
        if (eq == std::string::npos) throw Error("--strides takes INPUT=S0,S1,...");
        const std::string in = v.substr(0, eq);
        int idx = -1;
        for (size_t i = 0; i < p.info.inputs.size(); ++i)
          if (p.info.inputs[i].name == in || std::to_string(i) == in) idx = (int)i;
        size_t k = 0;
        while (k < p.images.size() && (int)p.images[k].input != idx) ++k;
        if (k == p.images.size()) throw Error("no image input " + in);
        strides[k] = parseList(v.substr(eq + 1));
        planeBytes[k] = imageBytes(p.images[k], strides[k], "input " + in);
      } else {
        throw Error("unknown option " + s);
      }
    }
    Captured cap;
    if (!like.empty()) cap = readCapture(like);

    size_t patchedSame = 0, likeSame = 0, count = 0;
    const ImageMap made = fileAt(f, kFile, kFile + kDev, kFile + kHost);
    for (size_t k = 0; k < p.bpuNodes.size(); ++k)
    for (uint32_t c = 0; c < p.bpuCores[k]; ++c) {
      const bool vsCapture = !like.empty() && k == likeNode && c == cap.core;
      std::vector<std::pair<int32_t, uint32_t>> uses;
      std::vector<StrideRegUse> sr;
      // SPU nodes: the ELF copy right after the file, the two tables after the spaces
      const bool spu = !f.nodes[p.bpuNodes[k]].spuCalls.empty();
      const uint64_t codeVa = kFile + alignUp(f.fileSize, kPage);
      const MemEntry code = vsCapture && spu && cap.mems.size() >= 3 ? cap.mems[cap.mems.size() - 3]
                                                                      : MemEntry{codeVa, f.spuElfSize, codeVa + kDev, codeVa + kHost};
      SpuParts sp;
      sp.spec.pid = vsCapture ? cap.spuPid : 4242;
      sp.spec.uid = vsCapture ? cap.spuUid : 1000;
      sp.spec.timeS = vsCapture ? cap.spuTimeS : 123456;
      DescriptorSpec s = nodeDescriptorSpec(f, p, k, c, vsCapture ? fileOf(f, p, k, c, cap) : made, s600CoreBase(), &uses, &sr,
                                            spu ? &code : nullptr, &sp);
      s.pid = vsCapture ? cap.pid : 4242;
      s.uid = vsCapture ? cap.uid : 1000;
      s.timeNs = vsCapture ? cap.timeNs : 123456789;
      if (vsCapture) s.objId = cap.objId;
      const Descriptor blank = buildDescriptor(s);   // what the runtime builds before binding
      // the strides and addresses, set in the spec
      for (const auto& u : uses) {
        MemEntry& m = s.mems[u.second];
        if (vsCapture) {
          if (u.second >= cap.mems.size()) throw Error("the capture has fewer memory entries");
          m.va = cap.mems[u.second].va;
          m.dev = cap.mems[u.second].dev;
          m.host = cap.mems[u.second].host;
        } else {
          m.va = kSpace + p.slots[u.first].ms * kSpaceStep;
          m.dev = m.va + kDev;
          m.host = m.va + kHost;
        }
        for (size_t i = 0; i < p.images.size(); ++i)
          if (p.images[i].slot == u.first) m.size = planeBytes[i];
      }
      for (const auto& u : sr) s.funccalls[u.funccall].gprs[u.gpr].value = strideRegister(strides[u.image][u.dim]);
      if (spu) {   // the two SPU tables, placed like the spaces
        for (uint32_t e : {sp.varsMem, sp.tableMem}) {
          MemEntry& m = s.mems[e];
          if (vsCapture) {
            if (e >= cap.mems.size()) throw Error("the capture has fewer memory entries");
            m.va = cap.mems[e].va;
            m.dev = cap.mems[e].dev;
            m.host = cap.mems[e].host;
          } else {
            m.va = kSpace + (f.memspaces.size() + (e == sp.tableMem)) * kSpaceStep;
            m.dev = m.va + kDev;
            m.host = m.va + kHost;
          }
        }
      }
      const Descriptor d = buildDescriptor(s);
      // ...and rewritten in place, as a Graph does
      std::vector<uint8_t> patched = blank.bytes;
      for (const auto& u : uses) {
        const MemEntry& m = s.mems[u.second];
        patchMemEntry(patched.data(), blank.pos[u.second], m.va, m.dev, m.host);
        patchU64(patched.data(), blank.pos[u.second].size, m.size);
      }
      if (spu)
        for (uint32_t e : {sp.varsMem, sp.tableMem}) patchMemEntry(patched.data(), blank.pos[e], s.mems[e].va, s.mems[e].dev, s.mems[e].host);
      for (const auto& u : sr)
        patchU64(patched.data(), blank.constPos[u.funccall][u.gpr], strideRegister(strides[u.image][u.dim]));
      patchedSame += patched == d.bytes;
      ++count;
      if (vsCapture) {
        const std::string what = "node " + std::to_string(k) + " against " + like;
        bool same = sameBytes(d.bytes, withOurPadding(d.bytes, cap.bytes), what);
        if (spu && !cap.spuVars.empty()) same = sameBytes(sp.vars, cap.spuVars, what + " SPU variables") && same;
        if (spu && !cap.spuTable.empty()) same = sameBytes(sp.table, cap.spuTable, what + " SPU table") && same;
        likeSame += same;
      }
      const std::string stem = std::string(argv[3]) + "/" + argv[2] + "." + std::to_string(k) +
                               (p.bpuCores[k] > 1 ? "." + std::to_string(c) : std::string());
      auto write = [](const std::string& out, const std::vector<uint8_t>& b) {
        FILE* o = std::fopen(out.c_str(), "wb");
        if (!o) throw Error("cannot write " + out);
        std::fwrite(b.data(), 1, b.size(), o);
        std::fclose(o);
      };
      write(stem + ".bin", d.bytes);
      if (spu) {
        write(stem + ".spuvars.bin", sp.vars);
        write(stem + ".spu.bin", sp.table);
      }
    }
    std::printf("%s: %zu descriptors written; patching a blank one in place gave the same bytes for %zu\n", argv[2],
                count, patchedSame);
    const bool ok = patchedSame == count && (like.empty() || likeSame == 1);
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bpurt_desc_dump: %s\n", e.what());
    return 2;
  }
}
