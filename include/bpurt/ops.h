// bpurt::ops — a small BLAS on the BPU: int8 matrix multiply with exact 32-bit sums.
//
// The BPU's tensor engine runs graphs compiled offline for fixed shapes; there is no compiler
// on the board. So the library ships a pack of precompiled tiles (C[T, N] = A[T, K] . B[K, N]
// for a ladder of shapes, see tools/ops/gen_gemm.py) and serves any M x K x N by tiling:
// inputs are copied into BPU memory tile by tile (zero-padded), the tiles run back to back
// while the CPU collects the finished ones, and sums over K beyond the largest tile are added
// on the CPU. Problems too small for the BPU to win run on the CPU instead, on an int8
// dot-product kernel (NEON SDOT). Either way every element of C is the exact sum.
//
// Why only this: a run on the BPU costs about 0.15 ms whatever it does, and the BPU reads and
// writes memory no faster than four CPU cores. What pays is heavy arithmetic per byte — int8
// matrix products from about 90 M multiply-adds up (on an RDK S100P, against the CPU kernel on
// six cores: 512 x 512 x 512 1.6x faster, 2048 x 2048 x 2048 10.7x, 4096 x 4096 x 4096 14x).
// Element-wise operations, transposes and reductions on their own do not, and are not here.
//
// RDK S100 / S100P only. The S600's tensor engine keeps about 16 significant bits once a sum
// passes 2^16, so it cannot give exact int32 sums: there every call runs on the CPU.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bpurt {
namespace ops {

/// Where a call runs. Auto: the BPU when the kernel pack is present and the estimate says it
/// is faster, else the CPU.
enum class Device { Auto, Bpu, Cpu };

struct GemmOptions {
  Device device = Device::Auto;
  /// CPU threads for the CPU kernel and for the copies around the BPU tiles, the caller
  /// included. 0: BPURT_CPU_THREADS if set, else every core this process may run on (at most 16).
  int cpu_threads = 0;
};

/// C[m, n] = sum over k of A[m, k] * B[k, n], for 0 <= m < M, 0 <= n < N, 0 <= k < K.
/// Row-major with leading dimensions (elements from one row to the next): lda >= K, ldb >= N,
/// ldc >= N. Every element is exact: the sum of K products of at most 2^14 in magnitude fits
/// int32 up to K = 131071; beyond, it wraps modulo 2^32 (on both devices). C must not overlap
/// A or B. M, N or K of 0 is allowed (K = 0 writes zeros). Ordinary memory or BPU memory, any
/// alignment. Throws bpurt::Error when Device::Bpu is asked for and the kernel pack is
/// missing, or a size is negative. Thread-safe; calls that use the BPU take turns.
void gemmS8S32(int64_t M, int64_t N, int64_t K, const int8_t* A, int64_t lda, const int8_t* B,
               int64_t ldb, int32_t* C, int64_t ldc, const GemmOptions& options = {});

/// What the last gemmS8S32() on this thread did.
struct GemmReport {
  Device device = Device::Cpu;  ///< where it ran (never Auto; Cpu for an empty problem)
  std::string tile;             ///< the BPU tile graph used, e.g. "gemm_s8s32_2048x2048x2048"
  int64_t launches = 0;         ///< BPU runs
  double estimate_ms = 0;       ///< the estimate the choice was made on
  double total_ms = 0;          ///< wall time of the call
  double bpu_ms = 0;            ///< the tiles' runs, summed (each from submit to the end of its wait)
  double stage_ms = 0;          ///< copying A and B into BPU memory
  double store_ms = 0;          ///< copying (and adding) finished tiles into C
  double wait_ms = 0;           ///< waiting for the BPU with nothing else to do
};
const GemmReport& lastGemm();

/// The kernel pack. Looked for, in order: $BPURT_OPS_DIR; <libdir>/../share/bpurt/ops next to
/// libbpurt.so. The file is gemm_<march>.hbm for a march this board runs (gemm_nashm.hbm on an
/// S100 / S100P; none on an S600, see above), with its manifest gemm_<march>.json beside it
/// (the tiles' measured times). Found on the first call that needs it, opened on the first that
/// uses the BPU, and kept until the process exits.
struct GemmKernels {
  bool found = false;
  std::string path;           ///< the .hbm, when found
  std::string march;          ///< its march
  std::string why_not;        ///< when not found: what was looked for, and where
  uint64_t bytes = 0;         ///< BPU memory it takes once loaded
  struct Tile {
    std::string graph;
    int64_t m = 0, k = 0, n = 0;
    double ms = 0;            ///< one run, as measured on an RDK S100P when the pack was made
  };
  std::vector<Tile> tiles;
};
const GemmKernels& gemmKernels();

/// The estimate gemmS8S32() decides on, without running anything: milliseconds on the BPU
/// (infinity when the pack is missing) and on the CPU with `cpu_threads` (0: the default).
struct GemmEstimate {
  double bpu_ms = 0, cpu_ms = 0;
  std::string tile;
  int64_t launches = 0;
};
GemmEstimate estimateGemm(int64_t M, int64_t N, int64_t K, int cpu_threads = 0);

/// Free the BPU memory the library keeps between calls: the copies of A and B, the tiles'
/// outputs and working memory (the kernel pack itself stays loaded). The next call allocates
/// again.
void releaseGemmBuffers();

}  // namespace ops
}  // namespace bpurt
