// Reader for the Nash BPU model container (`.hbm`), our own code.
//
// An .hbm is an ELF file whose sections hold
//   * a FlatBuffers table describing graphs, nodes, variables, types and memory spaces
//     (no schema ships with the toolchain, so the field numbers below are the ones we
//     worked out from many files),
//   * a string pool and a binary pool that table refers into,
//   * an embedded "ACU" ELF with the BPU instructions (.text) and the constants (.rodata),
//   * for most targets an embedded "VPU" ELF with vector-unit code and command tables,
//   * when a node calls code on the SPU (the RISC-V core inside the BPU, e.g. for Sort and
//     TopK), an embedded RISC-V ELF with that code.
// Both outer variants seen so far are read: ET_REL (hbdk linker output) and ET_EXEC (the
// toolchain's release builds).
//
// Everything here is parsed once and copied into plain structures; the file itself is
// unmapped when the constructor returns. Nothing in this file talks to the device.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bpurt {
namespace detail {

// Memory space kinds as stored in the file.
enum MsKind : uint32_t {
  kMsInput = 2,
  kMsInputPyramidY = 3,
  kMsInputPyramidUV = 4,
  kMsOutput = 5,
  kMsConstant = 6,
  kMsTemporary = 7,
  kMsIntermediate = 8,
};
enum MsLocation : uint8_t { kLocDdr = 1, kLocL1m = 2, kLocL2m = 3 };
enum Device : uint8_t { kDevBpu = 1, kDevCpu = 2, kDevDsp = 3 };
enum VarUsage : uint32_t { kUseInput = 1, kUseOutput = 2, kUseConstant = 3, kUseTemporary = 4, kUseCache = 6 };
enum RegKind : uint8_t { kRegTensorStride = 1, kRegMemspace = 3, kRegConstant = 4, kRegCoreBase = 6 };

// Type tags: 1..15 are scalars, 16 a tensor, 19 a string and 20 a fixed-size array (the last
// two only as CPU-op attributes).
enum TypeTag : uint8_t {
  kTagS4x2 = 1, kTagS8 = 2, kTagS16 = 3, kTagS32 = 4, kTagS64 = 5, kTagU8 = 6, kTagBool = 7,
  kTagU16 = 8, kTagU32 = 9, kTagU64 = 10, kTagF16 = 11, kTagF32 = 12, kTagF64 = 13,
  kTagVpuBf16 = 14, kTagVpuF32 = 15, kTagTensor = 16, kTagString = 19, kTagArray = 20,
};
size_t scalarSize(uint8_t tag);   // 0 when not a known scalar

// A dimension or stride the file marks as "given at run time" (e.g. an NV12 row pitch).
constexpr int64_t kDynamic = INT64_MIN;

struct Memspace {
  std::string name;
  uint32_t kind = 0;
  uint64_t alignment = 0;
  uint64_t size = 0;          // for the constant space: the size of the ACU .rodata
  uint8_t location = kLocDdr;
  bool unknown = false;       // carries fields this reader does not know
};

// How a tensor's stored integers map to real values: real = scale * (stored - zero_point),
// one scale and zero point per tensor, or one per index along `axis` when there are several.
// Releases from 4.14 on store this for the inputs and outputs of LLM graphs (s16 caches and
// logits, s8 weights' activations); the vendor's runtime reports the same numbers.
struct Quant {
  std::vector<float> scales;
  std::vector<int32_t> zeroPoints;
  int32_t axis = 0;
  int32_t storageMin = 0, storageMax = 0;   // the stored range, e.g. -32768..32767 for s16
  bool unknown = false;                     // a quantisation kind or field not decoded here
};

struct Type {
  uint8_t tag = 0;
  std::vector<int64_t> dims, strides;   // tensor
  uint32_t elem = 0;                    // tensor / array: index of the element type
  uint64_t memSize = 0;                 // tensor: bytes spanned (computed for old files)
  uint32_t count = 0;                   // array: element count
  int32_t quant = -1;                   // tensor: index into HbmFile::quants, -1 when none
  bool unknown = false;
};

struct Variable {
  std::string name;
  uint32_t memspace = 0;
  uint64_t offset = 0;        // inside its memspace (constants: inside .rodata)
  uint32_t type = 0;
  uint32_t semantic = 1;      // 1 normal, 4 image Y, 5 image UV
  bool unknown = false;
  // A constant scalar, array or string a CPU operator takes as an attribute: its bytes, read
  // from the constants when the file is parsed (a string without its terminating NUL).
  std::vector<uint8_t> value;
};

struct RegDemand {
  uint32_t reg = 0;
  uint8_t kind = 0;
  uint32_t memspace = 0;      // kRegMemspace
  uint64_t offset = 0;        // kRegMemspace: copied into the descriptor as is
  uint64_t value = 0;         // kRegConstant
  uint32_t core = 0;          // kRegCoreBase
  uint32_t var = 0;           // kRegTensorStride
  int32_t strideIndex = 0;    // kRegTensorStride
};

struct BpuTask {
  uint32_t core = 0;
  std::string symbol;         // the function in the ACU .text holding this task's instructions
  bool attrPresent = false;   // the file stores field 4; the descriptor then gets one extra table
  uint32_t attr = 0;          // its value: 0, or with SPU calls, how many the task makes
  std::vector<RegDemand> regs;
  uint64_t instrFileOffset = 0, instrSize = 0;
};

struct NodeVar {
  uint32_t var = 0;
  uint32_t usage = 0;
};

// Where an SPU call meets the node's own instructions: one of the core's hardware buffer
// counters. Before the call the SPU waits on one (the instructions count it up once the
// arguments are in L1M); after it, the SPU counts one up (the instructions wait on it before
// they read the results).
struct SpuSync {
  uint8_t pointType = 0;   // 1: a buffer counter, the only kind the vendor runtime takes
  uint8_t counter = 0;     // which buffer counter
  uint8_t kind = 0;        // kSpuWait or kSpuNotify
  bool unknown = false;
};
constexpr uint8_t kSpuSyncBufCnt = 1;
constexpr uint8_t kSpuWait = 1, kSpuNotify = 2;

// A BPU node's call into code on the SPU. The SPU runs a function of the file's SPU ELF on
// variables in on-chip memory that the node's own instructions fill and read back. A node
// compiled for several cores lists each core's calls, each naming its core.
struct SpuCall {
  std::string symbol;              // the function
  int64_t dynIndex = -1;           // its entry in the SPU ELF's .dynsym; -1 when not there
  std::vector<uint32_t> args;      // the variables it takes, in order
  std::vector<uint32_t> inputs, outputs;
  std::vector<SpuSync> pre, post;  // before and after the call
  uint32_t core = 0;               // the core whose task makes the call
  bool unknown = false;
};

struct Node {
  std::string name;
  uint8_t device = 0;
  std::vector<uint32_t> memspaces;   // the non-constant spaces the node binds
  std::vector<NodeVar> vars;
  uint64_t latencyNs = 0;
  std::vector<BpuTask> tasks;        // BPU
  std::vector<SpuCall> spuCalls;     // BPU: the calls its instructions make into SPU code
  std::string op;                    // CPU: operator signature
  std::vector<uint32_t> params;      // CPU: outputs, then inputs, then attributes
  bool unknown = false;
};

struct GraphMeta {
  std::string name;
  std::string description;           // toolchain-embedded JSON, often empty
  std::vector<uint32_t> nodes, inputs, outputs, memspaces;
  bool unknown = false;
};

// One load-time patch: the u32 at file offset `writeAt` becomes
// (load address + target + addend) >> shift, where the load address is the device address
// of the file's first byte.
struct Reloc {
  uint64_t writeAt = 0;
  uint64_t target = 0;
  int64_t addend = 0;
  uint8_t shift = 0;
};

class HbmFile {
 public:
  explicit HbmFile(const std::string& path);

  std::string path;
  uint64_t fileSize = 0;
  uint32_t marchCode = 0;
  std::string marchName;             // "nash-e", "nash-m", "nash-p" or "unknown(...)"
  std::string toolkit;               // version string of the first Version entry

  std::vector<GraphMeta> graphs;
  std::vector<std::string> descriptions;   // the root's Description table, in order (non-string kinds: "")
  std::vector<uint8_t> descriptionKinds;   // their kind field (1: a string)
  int64_t rootSlot11 = -1;                 // the root's slot 11: which description is the file's own
  std::vector<Memspace> memspaces;
  std::vector<Quant> quants;
  std::vector<Type> types;
  std::vector<Variable> variables;
  std::vector<Node> nodes;

  // The ACU constants and instructions, as file offsets.
  uint64_t rodataFileOffset = 0, rodataSize = 0;
  // The SPU ELF (section .horizon.spu_elf): where it lies in the file, and its bytes (tens of
  // KB); empty when there is none.
  uint64_t spuElfFileOffset = 0, spuElfSize = 0;
  std::vector<uint8_t> spuElf;
  std::vector<Reloc> relocs;
  std::vector<std::string> unknownFields;   // "Table.fN" for every field this reader skipped

  const Type& tensorType(uint32_t var) const;   // throws if the variable is not a tensor
  uint8_t elemTag(const Type& t) const;
};

}  // namespace detail
}  // namespace bpurt
