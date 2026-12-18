// Shared between the two halves of bpurt::ops: the CPU kernel (ops_cpu.cc, built with the
// int8 dot product) and the dispatcher with the BPU tiles (ops_gemm.cc).
#pragma once

#include <cstdint>

#include "cpu/worker_pool.h"

namespace bpurt {
namespace ops {
namespace detail {

// Threads for a call: `requested` if > 0, else BPURT_CPU_THREADS, else the cores this process
// may run on, at most 16.
int threadsFor(int requested);
// One pool per thread count, alive until the process exits; nullptr for one thread.
cpu::WorkerPool* poolFor(int threads);
// Run fn(arg, i) for i in [0, count) on `pool` (the caller included), or on the caller alone
// when there is no pool or it is busy with another thread's work.
void parallelFor(cpu::WorkerPool* pool, uint32_t count, void (*fn)(void*, uint32_t), void* arg);

// C = A . B on the CPU (int8 dot product, exact int32 sums), any M, N, K >= 0.
void cpuGemmS8S32(int64_t M, int64_t N, int64_t K, const int8_t* A, int64_t lda, const int8_t* B,
                  int64_t ldb, int32_t* C, int64_t ldc, int threads);

// Rows [r_begin, r_end) of a tile dst[rows][dcols]: dst[r][c] = src[(r0 + r) * ld + c0 + c] for
// r < vrows and c < vcols, zero elsewhere.
void copyWindowS8(int8_t* dst, int64_t dcols, const int8_t* src, int64_t ld, int64_t r0, int64_t c0,
                  int64_t vrows, int64_t vcols, int64_t r_begin, int64_t r_end);
// Rows [r_begin, r_end) of a finished tile t[..][tcols] into C at (r0, c0): C[(r0 + r) * ldc +
// c0 + c] for c < vcols, stored, or added (modulo 2^32) when `accumulate`. r_end <= vrows.
void storeTileS32(int32_t* C, int64_t ldc, const int32_t* t, int64_t tcols, bool accumulate, int64_t r0,
                  int64_t c0, int64_t vcols, int64_t r_begin, int64_t r_end);

}  // namespace detail
}  // namespace ops
}  // namespace bpurt
