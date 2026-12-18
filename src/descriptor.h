// The task descriptor libbpu's hb_bpu_task_pt_config() takes, built from .hbm metadata.
//
// One descriptor per (BPU node, core). Layout:
//   u64 header size | header FlatBuffer | basic FlatBuffer | "BASICEND" |
//   detail FlatBuffer | u32 crc32c(header) | u32 0 | u64 total size | "HBFW_END"
// The basic part lists every memory range the task touches (instructions, constants and
// the bound buffers) with the CPU address and both device-side addresses; libbpu checks
// it. The detail part, read by the BPU firmware, lists the function calls and what goes
// into each general-purpose register: a memory range plus an offset, or a constant.
//
// The three FlatBuffers are written with the plain back-to-front algorithm and the field
// order the vendor runtime uses, so the bytes match what it would produce for the same
// task. The crc covers only the header, so buffer addresses can be rewritten in place
// later without touching anything else: buildDescriptor() reports where each one sits.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace bpurt {
namespace detail {

struct MemEntry {
  uint64_t va = 0, size = 0, dev = 0, host = 0;   // CPU address, length, device / host IOVA
};

struct GprSpec {
  uint16_t reg = 0;
  bool memory = false;   // true: memory entry `index` + `value` (offset); false: constant `value`
  uint32_t index = 0;
  uint64_t value = 0;
};

struct FuncCallSpec {
  std::vector<GprSpec> gprs;
  std::vector<uint16_t> coreBaseRegs;   // registers listed again for multi-core binding
  bool attr = false;                    // the file's task carries field 4
  uint32_t attrValue = 0;               // its value (the task's SPU calls; usually 0)
  uint32_t instrMem = 0;                // memory entry holding the instructions
  uint64_t instrOffset = 0;
};

struct DescriptorSpec {
  std::vector<MemEntry> mems;
  std::vector<FuncCallSpec> funccalls;
  std::string name;
  uint64_t estTimeNs = 0;
  uint64_t objId = 0;
  uint32_t pid = 0;
  uint64_t uid = 1000;
  uint64_t timeNs = 0;
  std::array<uint32_t, 6> features{};
  uint32_t coreIndex = 0;
  int32_t spuTable = -1;   // a node with SPU calls: the memory entry holding its SPU table
};

// Byte offsets, inside the finished descriptor, of the address fields of one memory entry,
// and of its size.
struct MemFieldPos {
  uint32_t va = 0, dev = 0, host = 0, addrDev = 0, addrHost = 0;
  uint32_t size = 0;
};

struct Descriptor {
  std::vector<uint8_t> bytes;
  std::vector<MemFieldPos> pos;   // one per DescriptorSpec::mems entry
  // [function call][register]: where a constant register's u64 value sits; 0 for a memory
  // register or a constant 0, which is not stored. Any other value can be rewritten there.
  std::vector<std::vector<uint32_t>> constPos;
};

Descriptor buildDescriptor(const DescriptorSpec& spec);

// Rewrite the addresses of one memory entry in a finished descriptor.
void patchMemEntry(uint8_t* desc, const MemFieldPos& pos, uint64_t va, uint64_t dev, uint64_t host);
// Rewrite one u64 field (a memory entry's size, a non-zero constant register) in place.
void patchU64(uint8_t* desc, uint32_t pos, uint64_t value);

uint32_t crc32c(const uint8_t* data, size_t n);

// ---- nodes that call code on the SPU
//
// Such a descriptor lists three more memory entries after those of its function calls: a
// copy of the file's SPU ELF, a table of the calls' variables and a table describing the calls
// (its index goes into the task's field 5). The BPU firmware loads and links the ELF in place
// (the copy is changed on the first run), points each variable at its place in on-chip memory,
// and runs the functions when the node's instructions call them. Both tables are built here
// the way the vendor runtime builds them; nothing in them depends on where memory is.

// One argument of an SPU function: a tensor in on-chip memory (L1M).
struct SpuVarSpec {
  uint64_t l1mOffset = 0;
  uint32_t dtype = 0;   // the SPU's element type code (see spuElemType)
  uint32_t rank = 0;
};

// A point where the SPU meets the node's instructions, as the firmware takes it: one of the
// core's buffer counters, waited on (count `value`) before the call or counted up after it.
// `extra`: a fourth field the vendor runtime sets to 1 on every wait when the file counts
// each task's SPU calls (the task's field 4), and leaves out otherwise; what it asks of the
// firmware is not known.
struct SpuSyncSpec {
  uint8_t counter = 0;
  bool notify = false;
  uint16_t value = 0;
  uint8_t extra = 0;
};

struct SpuCallSpec {
  uint32_t function = 0;          // the function's index in the SPU ELF's .dynsym
  std::vector<uint32_t> args;     // its arguments: entries of the variable table, in order
  std::vector<SpuSyncSpec> pre, post;
};

struct SpuSpec {
  std::vector<SpuCallSpec> calls;
  std::vector<SpuVarSpec> vars;
  uint32_t codeMem = 0, varsMem = 0;   // the descriptor's memory entries of the ELF and the variable table
  uint32_t pid = 0;
  uint64_t uid = 1000;
  uint64_t timeS = 0;      // wall-clock seconds
};

constexpr uint32_t kSpuVarBytes = 0x40;   // one variable's entry in the variable table
// The SPU's code for an element type of the file (Type tags, hbm_file.h); 0 when none is known.
uint32_t spuElemType(uint8_t tag);
std::vector<uint8_t> buildSpuVariables(const SpuSpec& spec);
std::vector<uint8_t> buildSpuTable(const SpuSpec& spec);

}  // namespace detail
}  // namespace bpurt
