// f32 matrix product, bit for bit the vendor runtime's own native::MatMul kernel:
// C[m,n] = (((A[m,0] * B[0,n]) + A[m,1] * B[1,n]) + ...), every product and every sum rounded
// to float on its own, k in order. Vectorised across n: each lane is one output and sees its
// products in the same order, so the result does not change. No fused multiply-adds.
//
// Rows are strided (in bytes), elements inside a row contiguous.
#pragma once

#include <arm_neon.h>

#include <cstddef>

#include "cpu/matmul.h"   // rowAt

namespace bpurt {
namespace cpu {

template <int ROWS, int VECS>
inline void matmulStockBlock(const float* a, size_t sa, const float* b, size_t sb, float* c, size_t sc,
                             size_t k) {
  float32x4_t acc[ROWS][VECS];
  for (auto& row : acc)
    for (auto& v : row) v = vdupq_n_f32(0.0f);
  for (size_t p = 0; p < k; ++p) {
    const float* bp = rowAt(b, sb, p);
    float32x4_t bv[VECS];
    for (int j = 0; j < VECS; ++j) bv[j] = vld1q_f32(bp + 4 * j);
    for (int i = 0; i < ROWS; ++i) {
      const float32x4_t av = vdupq_n_f32(rowAt(a, sa, i)[p]);
      for (int j = 0; j < VECS; ++j) acc[i][j] = vaddq_f32(acc[i][j], vmulq_f32(bv[j], av));
    }
  }
  for (int i = 0; i < ROWS; ++i)
    for (int j = 0; j < VECS; ++j) vst1q_f32(rowAt(c, sc, i) + 4 * j, acc[i][j]);
}

template <int VECS>
inline void matmulStockColumns(const float* a, size_t sa, const float* b, size_t sb, float* c,
                               size_t sc, size_t m, size_t k) {
  size_t i = 0;
  for (; i + 4 <= m; i += 4) matmulStockBlock<4, VECS>(rowAt(a, sa, i), sa, b, sb, rowAt(c, sc, i), sc, k);
  for (; i < m; ++i) matmulStockBlock<1, VECS>(rowAt(a, sa, i), sa, b, sb, rowAt(c, sc, i), sc, k);
}

inline void matmulStock(const float* a, size_t sa, const float* b, size_t sb, float* c, size_t sc,
                        size_t m, size_t k, size_t n) {
  size_t j = 0;
  for (; j + 16 <= n; j += 16) matmulStockColumns<4>(a, sa, b + j, sb, c + j, sc, m, k);
  for (; j + 4 <= n; j += 4) matmulStockColumns<1>(a, sa, b + j, sb, c + j, sc, m, k);
  for (; j < n; ++j)
    for (size_t i = 0; i < m; ++i) {
      float acc = 0.0f;
      for (size_t p = 0; p < k; ++p) {
        const float prod = rowAt(a, sa, i)[p] * rowAt(b, sb, p)[j];
        acc = acc + prod;
      }
      rowAt(c, sc, i)[j] = acc;
    }
}

}  // namespace cpu
}  // namespace bpurt
