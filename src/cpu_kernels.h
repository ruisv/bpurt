// Kernels for the CPU operators a compiled graph leaves between its BPU segments, other than
// the f32 MatMul (graph.cc) and the views that only re-describe bytes (model.cc).
//
// Every kernel reproduces the vendor runtime's own kernel bit for bit on the layouts and
// attributes it accepts, and accepts nothing else: makeCpuKernel() says why it will not take
// an operator, and the graph is refused at load. The formulas were established by calling
// the vendor's kernels directly on inputs built to tell the candidates apart (ties, rounding,
// saturation, overflow, NaN), and tests/kernels_vs_stock.cc repeats that comparison on the
// board:
//
//   quant::quantize f32 -> s16     y = sat16(round_half_even(x * float(1 / scale)))
//   quant::dequantize s16|s32->f32 y = float(x) * float(scale), one scale or one per index of an axis
//   native::Cast                   f32 -> s32 truncates, saturates, NaN -> 0; s64 -> s32 / s8 keep
//                                  the low bits (saturate=false) or clamp (true); widening exact
//   native::ReduceSum s64, innermost axis
//                                  every element converted to float and added into one of six
//                                  float sums by its index mod 6, combined as
//                                  (s0 + (s2 + s4)) + (s1 + (s3 + s5)), truncated back to s64
//   native::Softmax f32, innermost axis
//                                  e = expf(x - max), y = e / (e0 + e1 + ... in order, in float)
//   native::Resize2dBilinearNHWC   source coordinate offset + step * o in double, floor, fraction
//                                  as float; two lerps along x, then one along y; edges repeated
//   native::Greater s32 -> bool    numpy broadcasting
//   native::ScatterND f32          out = data, then out[index] = update, in order
//   native::GatherND               rows of the table picked by the index tuples
//
// and in cpu_nn.cc (vectorised across outputs or groups, never within one sum, so each sum
// keeps the vendor's order):
//
//   native::MatMul f32 (Stock)     each output a sum in order of k of rounded products, from 0
//   native::LayerNorm, LayerNormNoAffine f32 / f16, over any set of axes
//                                  m = sum of x * (1/N) in index order; v = sum of
//                                  (d * d) * (1/N), d = x - m; y = (x - m) / sqrtf(v + eps);
//                                  affine y * w + b. f16: statistics in float, the normalised
//                                  value rounded to f16 before the affine step, which is float
//                                  again and rounded at the end
//   native::Linear f32             y = b + x0 * W[n,0] + x1 * W[n,1] + ..., in order, unfused
//   native::Linear f16             the same in f16 with fused multiply-adds: acc = f16(b), then
//                                  acc = fma16(x, W, acc) in order of k
//   quant::BlockQuantize f32 -> s8 one block per row: s = max|x| * (1 / 127) + 2^-128 (an
//                                  all-zero row gets 2^-128, not 0); q = round_half_even(x / s)
//   native::BlockQuantizedTransRhsMatmul s8 x s8^T -> f32
//                                  y = float(exact integer dot product) * (sl[m] * sr[n])
//
// and in cpu_sort.cc:
//
//   native::Sort f32 / f16 / s8 / s16 / s32 / s64, s8 / s16 / s32 / s64 indices, any axis
//                                  each row as pairs (value, index narrowed to the index type),
//                                  ordered by a.v < b.v || (a.v == b.v && a.i < b.i) (a.v > b.v
//                                  when descending) with libstdc++'s std::sort, std::stable_sort
//                                  when stable — the same steps, which decide where NaNs go
//
// A native::View over the same bytes needs no kernel (model.cc); one whose output lies
// elsewhere is refused: the vendor's kernel writes nothing then, and no model has one.
//
// Where the vendor's kernel would read or write outside a tensor (an index out of range) the
// result cannot be reproduced; these kernels throw Error instead.
//
// Compiled with -ffp-contract=off: a fused multiply-add rounds once where the vendor's kernels
// round twice.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "bpurt/runtime.h"

namespace bpurt {
namespace cpu {
class WorkerPool;
}
namespace detail {

constexpr int kMaxRank = 8;

// A tensor's layout: element type, shape, byte strides.
struct TensorDesc {
  DType dtype = DType::Unknown;
  int rank = 0;
  int64_t dims[kMaxRank] = {};
  int64_t strides[kMaxRank] = {};
  bool constant = false;   // part of the model: the same bytes on every run
};

// An attribute of a CPU operator, as the file stores it: a scalar, an array or a string.
struct Attr {
  enum Kind : uint8_t { kScalar, kArray, kString } kind = kScalar;
  DType dtype = DType::Unknown;   // scalar / array element
  std::vector<uint8_t> bytes;     // little endian, packed; a string's characters
};

// Cores to split a kernel across: the calling thread plus the pool's workers.
struct Threads {
  cpu::WorkerPool* pool = nullptr;
  int count = 1;
};

class CpuKernel {
 public:
  virtual ~CpuKernel() = default;
  // Once, before the first run, with the addresses of the operands that are constants (the
  // others null): a kernel may check them and derive what it needs from them. Throws Error.
  virtual void prepare(const std::vector<const uint8_t*>& constants) { (void)constants; }
  // Run on the operands at `ptrs` (outputs first, then inputs, as the operator lists them).
  // Throws Error when the data asks for something the vendor's kernel does out of bounds.
  virtual void run(const std::vector<uint8_t*>& ptrs, const Threads& threads) = 0;
};

// The kernel for operator `op` (its name, e.g. "quant::quantize") on these tensors (outputs,
// then inputs) and attributes, or nullptr with the reason in `why`. `overlap(i, j)` tells
// whether tensors i and j may share bytes; `same(i, j)` whether they are the same bytes in the
// same layout.
struct CpuOperands {
  std::vector<TensorDesc> tensors;   // outputs first, then inputs
  size_t outputs = 1;
  std::vector<Attr> attrs;
  std::vector<std::vector<bool>> overlap, same;   // [i][j]
};
std::unique_ptr<CpuKernel> makeCpuKernel(const std::string& op, const CpuOperands& operands, std::string* why);

// The kernels of cpu_nn.cc and cpu_sort.cc, which makeCpuKernel() hands these operators to.
std::unique_ptr<CpuKernel> makeLayerNorm(const CpuOperands& o, bool affine, std::string* why);
std::unique_ptr<CpuKernel> makeLinear(const CpuOperands& o, std::string* why);
std::unique_ptr<CpuKernel> makeBlockQuantize(const CpuOperands& o, std::string* why);
std::unique_ptr<CpuKernel> makeBlockQuantizedMatmul(const CpuOperands& o, std::string* why);
std::unique_ptr<CpuKernel> makeSort(const CpuOperands& o, std::string* why);

// C[m,n] = A[m,:] x B[:,n] in f32, bit for bit the vendor's native::MatMul (MatMulKernel::Stock).
// Row strides in bytes; elements of a row contiguous.
void matmulStockF32(const float* a, size_t sa, const float* b, size_t sb, float* c, size_t sc, size_t m, size_t k,
                    size_t n);

// Whether makeCpuKernel() knows operator `op` at all.
bool cpuKernelKnown(const std::string& op);

// Bytes from the first element to the end of the last; 0 for an empty tensor.
uint64_t spanOf(const TensorDesc& t);

}  // namespace detail
}  // namespace bpurt
