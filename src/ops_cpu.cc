// bpurt::ops on the CPU: the int8 GEMM kernel (SDOT, the Cortex-A78AE's int8 dot product) and
// the copies around the BPU tiles. Built with -march=armv8.2-a+dotprod (CMakeLists.txt).
#include <sched.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "ops_internal.h"

namespace bpurt {
namespace ops {
namespace detail {

int threadsFor(int requested) {
  if (requested > 0) return std::min(requested, 16);
  if (const char* e = std::getenv("BPURT_CPU_THREADS")) {
    const int v = std::atoi(e);
    if (v >= 1) return std::min(v, 16);
  }
  cpu_set_t set;
  CPU_ZERO(&set);
  const int cores = sched_getaffinity(0, sizeof set, &set) == 0 ? CPU_COUNT(&set) : 1;
  return std::max(1, std::min(cores, 16));
}

cpu::WorkerPool* poolFor(int threads) {
  if (threads <= 1) return nullptr;
  static std::mutex mu;
  static std::map<int, cpu::WorkerPool*> pools;
  std::lock_guard<std::mutex> l(mu);
  auto& p = pools[threads];
  if (!p) p = new cpu::WorkerPool(threads);   // lives until the process exits (detached workers)
  return p;
}

void parallelFor(cpu::WorkerPool* pool, uint32_t count, void (*fn)(void*, uint32_t), void* arg) {
  if (pool && count > 1 && pool->run(fn, arg, count)) return;
  for (uint32_t i = 0; i < count; ++i) fn(arg, i);
}

namespace {

// ---------------------------------------------------------------- packing
// A row block of 8 rows: [K4][8 rows][4 bytes]; a column block of 8 columns: [K4][8 cols][4].
// Rows / columns past the matrix and k past K are zeros, so the kernel needs no edge cases.

void packRows8(const int8_t* A, int64_t lda, int64_t rows, int64_t K, int64_t K4, int8_t* out) {
  for (int64_t r = 0; r < 8; ++r) {
    const int8_t* src = r < rows ? A + r * lda : nullptr;
    for (int64_t k4 = 0; k4 < K4; ++k4) {
      int8_t* d = out + (k4 * 8 + r) * 4;
      if (src && k4 * 4 + 4 <= K) {
        std::memcpy(d, src + k4 * 4, 4);
      } else {
        for (int q = 0; q < 4; ++q) d[q] = (src && k4 * 4 + q < K) ? src[k4 * 4 + q] : 0;
      }
    }
  }
}

void packCols8(const int8_t* B, int64_t ldb, int64_t cols, int64_t K, int64_t K4, int8_t* out) {
  for (int64_t k4 = 0; k4 < K4; ++k4) {
    int8_t* d = out + k4 * 32;
    for (int q = 0; q < 4; ++q) {
      const int64_t k = k4 * 4 + q;
      const int8_t* row = k < K ? B + k * ldb : nullptr;
      for (int64_t c = 0; c < 8; ++c) d[c * 4 + q] = (row && c < cols) ? row[c] : 0;
    }
  }
}

// ---------------------------------------------------------------- the 8x8 kernel
// c[r][*] += a[k4][r][0..3] . b[k4][c][0..3] over k4: 16 SDOTs per 64 bytes loaded.
inline void kern8x8(const int8_t* a, const int8_t* b, int64_t K4, int32_t* out /* [8][8] */) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
  int32x4_t c[8][2];
  for (int r = 0; r < 8; ++r) c[r][0] = c[r][1] = vdupq_n_s32(0);
  for (int64_t k = 0; k < K4; ++k) {
    const int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16), b0 = vld1q_s8(b), b1 = vld1q_s8(b + 16);
    a += 32;
    b += 32;
    c[0][0] = vdotq_laneq_s32(c[0][0], b0, a0, 0); c[0][1] = vdotq_laneq_s32(c[0][1], b1, a0, 0);
    c[1][0] = vdotq_laneq_s32(c[1][0], b0, a0, 1); c[1][1] = vdotq_laneq_s32(c[1][1], b1, a0, 1);
    c[2][0] = vdotq_laneq_s32(c[2][0], b0, a0, 2); c[2][1] = vdotq_laneq_s32(c[2][1], b1, a0, 2);
    c[3][0] = vdotq_laneq_s32(c[3][0], b0, a0, 3); c[3][1] = vdotq_laneq_s32(c[3][1], b1, a0, 3);
    c[4][0] = vdotq_laneq_s32(c[4][0], b0, a1, 0); c[4][1] = vdotq_laneq_s32(c[4][1], b1, a1, 0);
    c[5][0] = vdotq_laneq_s32(c[5][0], b0, a1, 1); c[5][1] = vdotq_laneq_s32(c[5][1], b1, a1, 1);
    c[6][0] = vdotq_laneq_s32(c[6][0], b0, a1, 2); c[6][1] = vdotq_laneq_s32(c[6][1], b1, a1, 2);
    c[7][0] = vdotq_laneq_s32(c[7][0], b0, a1, 3); c[7][1] = vdotq_laneq_s32(c[7][1], b1, a1, 3);
  }
  for (int r = 0; r < 8; ++r) {
    vst1q_s32(out + r * 8, c[r][0]);
    vst1q_s32(out + r * 8 + 4, c[r][1]);
  }
#else
  // Portable reference (the library is built for the boards; this keeps other builds honest).
  for (int r = 0; r < 8; ++r)
    for (int col = 0; col < 8; ++col) {
      uint32_t s = 0;
      for (int64_t k = 0; k < K4; ++k)
        for (int q = 0; q < 4; ++q)
          s += uint32_t(int32_t(a[(k * 8 + r) * 4 + q]) * int32_t(b[(k * 8 + col) * 4 + q]));
      out[r * 8 + col] = int32_t(s);
    }
#endif
}

struct CpuJob {
  int64_t M, N, K, K4, MB, NB, lda, ldb, ldc;
  const int8_t *A, *B;
  int32_t* C;
  int8_t *Ap, *Bp;
  int64_t mchunk, nchunk, mchunks, nchunks;
};

void packAJob(void* p, uint32_t i) {
  auto& j = *static_cast<CpuJob*>(p);
  const int64_t mb = i;
  packRows8(j.A + mb * 8 * j.lda, j.lda, std::min<int64_t>(8, j.M - mb * 8), j.K, j.K4, j.Ap + mb * j.K4 * 32);
}

void packBJob(void* p, uint32_t i) {
  auto& j = *static_cast<CpuJob*>(p);
  const int64_t nb = i;
  packCols8(j.B + nb * 8, j.ldb, std::min<int64_t>(8, j.N - nb * 8), j.K, j.K4, j.Bp + nb * j.K4 * 32);
}

void computeJob(void* p, uint32_t i) {
  auto& j = *static_cast<CpuJob*>(p);
  const int64_t nc = i / j.mchunks, mc = i % j.mchunks;
  alignas(64) int32_t tile[64];
  for (int64_t nb = nc * j.nchunk; nb < std::min(j.NB, (nc + 1) * j.nchunk); ++nb) {
    for (int64_t mb = mc * j.mchunk; mb < std::min(j.MB, (mc + 1) * j.mchunk); ++mb) {
      kern8x8(j.Ap + mb * j.K4 * 32, j.Bp + nb * j.K4 * 32, j.K4, tile);
      const int64_t rows = std::min<int64_t>(8, j.M - mb * 8), cols = std::min<int64_t>(8, j.N - nb * 8);
      int32_t* c = j.C + mb * 8 * j.ldc + nb * 8;
      for (int64_t r = 0; r < rows; ++r) std::memcpy(c + r * j.ldc, tile + r * 8, cols * 4);
    }
  }
}

// Packed copies, kept per thread between calls.
struct Scratch {
  std::vector<int8_t> a, b;
};

}  // namespace

void cpuGemmS8S32(int64_t M, int64_t N, int64_t K, const int8_t* A, int64_t lda, const int8_t* B,
                  int64_t ldb, int32_t* C, int64_t ldc, int threads) {
  if (M == 0 || N == 0) return;
  if (K == 0) {
    for (int64_t r = 0; r < M; ++r) std::memset(C + r * ldc, 0, N * 4);
    return;
  }
  static thread_local Scratch s;
  CpuJob j{};
  j.M = M; j.N = N; j.K = K; j.K4 = (K + 3) / 4; j.MB = (M + 7) / 8; j.NB = (N + 7) / 8;
  j.lda = lda; j.ldb = ldb; j.ldc = ldc; j.A = A; j.B = B; j.C = C;
  s.a.resize(j.MB * j.K4 * 32);
  s.b.resize(j.NB * j.K4 * 32);
  j.Ap = s.a.data();
  j.Bp = s.b.data();
  // Work items: 64 columns x 64 rows of C (8 x 8 blocks), fewer rows when that leaves the
  // threads idle.
  j.nchunk = 8;
  j.nchunks = (j.NB + j.nchunk - 1) / j.nchunk;
  j.mchunk = 8;
  while (j.mchunk > 1 && j.nchunks * ((j.MB + j.mchunk - 1) / j.mchunk) < 4 * threads) j.mchunk /= 2;
  j.mchunks = (j.MB + j.mchunk - 1) / j.mchunk;
  cpu::WorkerPool* pool = poolFor(threads);
  parallelFor(pool, uint32_t(j.MB), packAJob, &j);
  parallelFor(pool, uint32_t(j.NB), packBJob, &j);
  parallelFor(pool, uint32_t(j.nchunks * j.mchunks), computeJob, &j);
}

void copyWindowS8(int8_t* dst, int64_t dcols, const int8_t* src, int64_t ld, int64_t r0, int64_t c0,
                  int64_t vrows, int64_t vcols, int64_t r_begin, int64_t r_end) {
  for (int64_t r = r_begin; r < r_end; ++r) {
    int8_t* d = dst + r * dcols;
    if (r < vrows) {
      std::memcpy(d, src + (r0 + r) * ld + c0, vcols);
      if (vcols < dcols) std::memset(d + vcols, 0, dcols - vcols);
    } else {
      std::memset(d, 0, dcols);
    }
  }
}

void storeTileS32(int32_t* C, int64_t ldc, const int32_t* t, int64_t tcols, bool accumulate, int64_t r0,
                  int64_t c0, int64_t vcols, int64_t r_begin, int64_t r_end) {
  for (int64_t r = r_begin; r < r_end; ++r) {
    int32_t* d = C + (r0 + r) * ldc + c0;
    const int32_t* s = t + r * tcols;
    if (!accumulate) {
      std::memcpy(d, s, vcols * 4);
      continue;
    }
    int64_t c = 0;
#if defined(__aarch64__)
    for (; c + 4 <= vcols; c += 4)   // wraps modulo 2^32, like the products themselves
      vst1q_s32(d + c, vreinterpretq_s32_u32(vaddq_u32(vreinterpretq_u32_s32(vld1q_s32(d + c)),
                                                       vreinterpretq_u32_s32(vld1q_s32(s + c)))));
#endif
    for (; c < vcols; ++c) d[c] = int32_t(uint32_t(d[c]) + uint32_t(s[c]));
  }
}

}  // namespace detail
}  // namespace ops
}  // namespace bpurt
