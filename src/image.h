// Inputs whose strides are given at run time: the planes of an NV12 image.
//
// A graph compiled for NV12 input takes the luma plane and the interleaved chroma plane as
// two inputs: dims [1, H, W, 1] and [1, H/2, W/2, 2] of u8, each in a memory space of its own
// kind (pyramid Y / pyramid UV) with the matching semantic (image Y / UV). The column and
// channel strides are fixed by the file; the row and batch strides are not, so that a frame
// can be used where a decoder or camera left it, rows padded to whatever that hardware likes.
// The compiled code reads each plane's row stride from a register the task descriptor sets.
//
// What the vendor runtime does with such an input, observed on the boards for every NV12
// model at hand (S100P: nash-m and nash-e files; S600: nash-p files; row strides from the
// tightest to 4 MiB, Y and UV strides alike or not, the two planes in separate buffers or
// in one):
//   * it requires every stride the caller gives to be a multiple of the plane's alignment —
//     the alignment the file asks for its memory space: 32 bytes in nash-m and nash-e files,
//     64 in nash-p files —, the row stride to be at least the bytes of a row, the batch
//     stride at least the plane's tightest size, the buffer to hold batch stride x batch
//     bytes and to start on that alignment;
//   * it writes row stride / 32 into the plane's stride register on every target, and batch
//     stride x batch as the size of the plane's memory entry; nothing else changes;
//   * the outputs are the same for every stride when the pixels are: the padding is not read.
// This module does exactly that, with one rule stricter: the batch stride must cover every
// row (rows x row stride). The vendor runtime accepts less and then declares less memory to
// the driver than the BPU reads.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bpurt {

struct TensorInfo;

namespace detail {

class HbmFile;
struct RegDemand;
struct Plan;

// Variable semantics (what an input means to the runtime).
enum Semantic : uint32_t { kSemNormal = 1, kSemImageY = 4, kSemImageUV = 5 };

// The stride register counts in this unit on every target seen; the strides a caller may
// give are multiples of the plane's alignment, itself a multiple of this.
constexpr int64_t kStrideUnit = 32;
// The largest row stride run on the board. Larger ones may well work; they were not tried.
constexpr int64_t kMaxRowStride = 4 << 20;

struct ImageInput {
  uint32_t input = 0;              // graph input index
  uint32_t var = 0;                // its variable in the file
  int32_t slot = -1;
  std::vector<int64_t> dims;
  std::vector<int64_t> fixed;      // the file's strides; -1 where the caller gives one
  std::vector<int64_t> tightest;   // the smallest strides allowed, used until others are set
  int64_t align = kStrideUnit;     // every stride given, and the plane's start, a multiple of it
};

// A stride register of a task descriptor: function call `funccall`, its register `gpr`,
// holds the stride of dimension `dim` of image input `image` (an index into Plan::images).
struct StrideRegUse {
  uint32_t funccall = 0, gpr = 0, image = 0, dim = 0;
};

// Plan graph input `input` (variable `var`) as an image input: check it, add it to p.images,
// size its slot for the tightest strides and describe it in `t` (strides -1 where the caller
// gives them, sizes for the tightest ones). Returns why it cannot be run, or "".
std::string planImageInput(const HbmFile& f, Plan& p, uint32_t input, uint32_t var, TensorInfo* t);

// Can this module fill in a stride register? "" when it can.
std::string checkStrideDemand(const HbmFile& f, const Plan& p, const RegDemand& r);

// The image input and dimension a stride register reads; only after checkStrideDemand passed.
StrideRegUse strideTarget(const Plan& p, const RegDemand& r);

// Check strides a caller gives for an image input (named `what` in errors), all dimensions,
// outermost first. Returns the bytes a buffer bound to it must hold. Throws Error.
uint64_t imageBytes(const ImageInput& im, const std::vector<int64_t>& strides, const std::string& what);

inline uint64_t strideRegister(int64_t stride) { return (uint64_t)stride / (uint64_t)kStrideUnit; }

}  // namespace detail
}  // namespace bpurt
