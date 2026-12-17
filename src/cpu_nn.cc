// CPU kernels for the network operators a graph can leave on the CPU — normalisation, linear
// layers, block quantisation, the stock f32 MatMul. cpu_kernels.h says what each computes; the
// formulas were found by calling the vendor's kernels on inputs built to tell candidates apart.
//
// The vendor's kernels here are its scalar reference ones. These are vectorised only across
// outputs or across groups, never inside one sum, so every sum keeps the vendor's order and
// every value its rounding. Compiled with -ffp-contract=off: an fma is written out where one
// is meant.
#include <arm_neon.h>

#include <cmath>
#include <cstring>

#include "cpu/matmul_stock.h"
#include "cpu_common.h"

namespace bpurt {
namespace detail {

void matmulStockF32(const float* a, size_t sa, const float* b, size_t sb, float* c, size_t sc, size_t m, size_t k,
                    size_t n) {
  cpu::matmulStock(a, sa, b, sb, c, sc, m, k, n);
}

namespace {

using f16 = __fp16;

inline float load(const uint8_t* p, DType t) {
  if (t == DType::F32) {
    float v;
    std::memcpy(&v, p, 4);
    return v;
  }
  f16 h;
  std::memcpy(&h, p, 2);
  return (float)h;
}
inline void store(uint8_t* p, DType t, float v) {
  if (t == DType::F32) {
    std::memcpy(p, &v, 4);
    return;
  }
  const f16 h = (f16)v;
  std::memcpy(p, &h, 2);
}
// A float rounded to f16 and back.
inline float toHalf(float v) { return (float)(f16)v; }

// ---------------------------------------------------------------- native::LayerNorm(NoAffine)

// groups: every index of the axes kept; members: the axes reduced, in index order.
class LayerNorm : public CpuKernel {
 public:
  LayerNorm(DType t, bool affine, const Rows<2>& groups, const Rows<4>& members, float eps, bool lanes)
      : t_(t), affine_(affine), groups_(groups), members_(members), eps_(eps), lanes_(lanes) {
    n_ = members_.count();
    invN_ = 1.0f / (float)n_;
  }
  void run(const std::vector<uint8_t*>& p, const Threads& th) override {
    uint8_t* const out = p[0];
    const uint8_t* const in = p[1];
    const uint8_t* const w = affine_ ? p[2] : nullptr;
    const uint8_t* const b = affine_ ? p[3] : nullptr;
    const int64_t gin = groups_.innerStride(1), gout = groups_.innerStride(0), inner = groups_.inner();
    // Work items: one group each, or four neighbouring ones (the last of a row may hold fewer).
    const int64_t per = lanes_ ? (inner + 3) / 4 : inner;
    auto body = [&](int64_t lo, int64_t hi) {
      for (int64_t it = lo; it < hi; ++it) {
        const int64_t r = it / per, c = it % per;
        int64_t off[2];
        groups_.offsets(r, off);
        if (!lanes_) {
          oneGroup(out + off[0] + c * gout, in + off[1] + c * gin, w, b);
          continue;
        }
        int64_t g = c * 4;
        if (g + 4 <= inner) fourGroups(out + off[0] + g * gout, in + off[1] + g * gin);
        else
          for (; g < inner; ++g) oneGroup(out + off[0] + g * gout, in + off[1] + g * gin, w, b);
      }
    };
    parallelFor(th, groups_.rows() * per, (uint64_t)groups_.count() * n_ * 12, body);
  }

 private:
  template <class Fn>
  void eachMember(Fn&& fn) const {
    members_.eachSpan(0, n_, [&](const int64_t* off, int64_t n) {
      for (int64_t i = 0; i < n; ++i)
        fn(off[0] + i * members_.innerStride(0), off[1] + i * members_.innerStride(1),
           off[2] + i * members_.innerStride(2), off[3] + i * members_.innerStride(3));
    });
  }
  void oneGroup(uint8_t* out, const uint8_t* in, const uint8_t* w, const uint8_t* b) const {
    float m = 0.0f;
    eachMember([&](int64_t, int64_t oi, int64_t, int64_t) { m = m + load(in + oi, t_) * invN_; });
    float v = 0.0f;
    eachMember([&](int64_t, int64_t oi, int64_t, int64_t) {
      const float d = load(in + oi, t_) - m;
      v = v + (d * d) * invN_;
    });
    const float sd = std::sqrt(v + eps_);
    eachMember([&](int64_t oo, int64_t oi, int64_t ow, int64_t ob) {
      float y = (load(in + oi, t_) - m) / sd;
      if (affine_) {
        if (t_ == DType::F16) y = toHalf(y);   // normalised in f16, then the affine step in float
        y = y * load(w + ow, t_) + load(b + ob, t_);
      }
      store(out + oo, t_, y);
    });
  }
  // Four neighbouring groups at once, one per lane (no affine; the groups' members sit at the
  // same offsets from each group's start, and the groups' starts are adjacent elements).
  void fourGroups(uint8_t* out, const uint8_t* in) const {
    auto ld = [&](int64_t oi) -> float32x4_t {
      if (t_ == DType::F32) return vld1q_f32(reinterpret_cast<const float*>(in + oi));
      return vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t*>(in + oi)));
    };
    const float32x4_t iN = vdupq_n_f32(invN_);
    float32x4_t m = vdupq_n_f32(0.0f);
    eachMember([&](int64_t, int64_t oi, int64_t, int64_t) { m = vaddq_f32(m, vmulq_f32(ld(oi), iN)); });
    float32x4_t v = vdupq_n_f32(0.0f);
    eachMember([&](int64_t, int64_t oi, int64_t, int64_t) {
      const float32x4_t d = vsubq_f32(ld(oi), m);
      v = vaddq_f32(v, vmulq_f32(vmulq_f32(d, d), iN));
    });
    const float32x4_t sd = vsqrtq_f32(vaddq_f32(v, vdupq_n_f32(eps_)));
    eachMember([&](int64_t oo, int64_t oi, int64_t, int64_t) {
      const float32x4_t y = vdivq_f32(vsubq_f32(ld(oi), m), sd);
      if (t_ == DType::F32) vst1q_f32(reinterpret_cast<float*>(out + oo), y);
      else vst1_f16(reinterpret_cast<float16_t*>(out + oo), vcvt_f16_f32(y));
    });
  }

  DType t_;
  bool affine_;
  Rows<2> groups_;    // out, in
  Rows<4> members_;   // out, in, weight, bias
  float eps_;
  bool lanes_;
  int64_t n_ = 1;
  float invN_ = 1.0f;
};

}  // namespace

std::unique_ptr<CpuKernel> makeLayerNorm(const CpuOperands& o, bool affine, std::string* why) {
  // (out, in[, weight, bias]; int64_t[] axes, float eps)
  if (!(*why = shapeOf(o, affine ? 4 : 2, 2)).empty()) return nullptr;
  const TensorDesc &out = o.tensors[0], &in = o.tensors[1];
  const DType t = in.dtype;
  if (t != DType::F32 && t != DType::F16) return *why = "is not over f32 or f16", nullptr;
  if (out.dtype != t) return *why = "changes the element type", nullptr;
  if (!sameDims(out, in)) return *why = "changes the shape", nullptr;
  std::vector<int64_t> axes;
  float eps = 0;
  if (!attrI64s(o.attrs[0], &axes) || !attrF32(o.attrs[1], &eps)) return *why = "has attributes of other types", nullptr;
  const int r = in.rank;
  std::vector<bool> red(r, false);
  for (int64_t a : axes) {
    const int64_t d = a < 0 ? a + r : a;
    if (d < 0 || d >= r || red[d]) return *why = "has an axis out of range or twice", nullptr;
    red[d] = true;
  }
  if (axes.empty()) return *why = "reduces over no axis", nullptr;
  if (!(*why = disjointFrom(o, 0, affine ? std::initializer_list<size_t>{1, 2, 3} : std::initializer_list<size_t>{1}))
           .empty())
    return nullptr;

  // The weight and bias: compared only as the usual layer norm has them, varying along the
  // reduced axes, which are the innermost ones, and the same along the others.
  int64_t ws[kMaxRank] = {}, bs[kMaxRank] = {};
  if (affine) {
    for (int d = 0; d < r; ++d)
      if (red[d] != (d >= r - (int)axes.size())) return *why = "has an affine step over axes that are not the innermost", nullptr;
    for (int k = 2; k < 4; ++k) {
      const TensorDesc& p = o.tensors[k];
      if (p.dtype != t) return *why = "has a weight or bias of another element type", nullptr;
      if (p.rank > r) return *why = "has a weight or bias of a higher rank", nullptr;
      int64_t* s = k == 2 ? ws : bs;
      for (int i = 0; i < p.rank; ++i) {   // aligned to the innermost dimensions
        const int d = r - p.rank + i;
        if (p.dims[i] == in.dims[d] && red[d]) s[d] = p.strides[i];
        else if (p.dims[i] != 1) return *why = "has a weight or bias that does not follow the reduced axes", nullptr;
      }
      for (int d = 0; d < r; ++d)
        if (red[d] && in.dims[d] > 1 && s[d] == 0) return *why = "has a weight or bias that does not cover the reduced axes", nullptr;
    }
  }
  int64_t kd[kMaxRank], ko[kMaxRank], ki[kMaxRank], md[kMaxRank], mo[kMaxRank], mi[kMaxRank], mw[kMaxRank], mb[kMaxRank];
  int nk = 0, nm = 0;
  for (int d = 0; d < r; ++d) {
    if (red[d]) {
      md[nm] = in.dims[d];
      mo[nm] = out.strides[d];
      mi[nm] = in.strides[d];
      mw[nm] = ws[d];
      mb[nm] = bs[d];
      ++nm;
    } else {
      kd[nk] = in.dims[d];
      ko[nk] = out.strides[d];
      ki[nk] = in.strides[d];
      ++nk;
    }
  }
  Rows<2> groups;
  Rows<4> members;
  const int64_t* gs[2] = {ko, ki};
  const int64_t* ms[4] = {mo, mi, mw, mb};
  if (!groups.init(nk, kd, gs) || !members.init(nm, md, ms)) return *why = "layout", nullptr;
  const int64_t e = (int64_t)dtypeSize(t);
  // Four groups per vector where neighbouring groups are neighbouring elements.
  const bool lanes = !affine && groups.inner() >= 4 && groups.innerStride(0) == e && groups.innerStride(1) == e;
  return std::make_unique<LayerNorm>(t, affine, groups, members, eps, lanes);
}

namespace {

// ---------------------------------------------------------------- native::Linear

// y[.., n] = b[n] + sum_k x[.., k] * W[n, k], in order of k. f32: every product and sum
// rounded on its own. f16: each step b + x * w computed in float (the product is exact
// there) and rounded to f16 — two roundings, as the vendor's kernel does, not one fused one.
class Linear : public CpuKernel {
 public:
  static constexpr int kCols = 16;   // outputs per block: 4 vectors of 4
  Linear(DType t, const Rows<2>& rows, int64_t k, int64_t n, int64_t sw0, int64_t sw1, int64_t sb)
      : t_(t), rows_(rows), k_(k), n_(n), sw0_(sw0), sw1_(sw1), sb_(sb) {
    np_ = (n_ + kCols - 1) / kCols * kCols;
  }
  void prepare(const std::vector<const uint8_t*>& c) override {
    // W [n, k] -> wt [k, np] (columns past n zero), and the bias, both in float: f16 values
    // are exact in float.
    const uint8_t* w = c[2];
    const uint8_t* b = c[3];
    wt_.assign((size_t)(k_ * np_), 0.0f);
    bias_.assign((size_t)np_, 0.0f);
    for (int64_t j = 0; j < n_; ++j) {
      for (int64_t i = 0; i < k_; ++i) wt_[(size_t)(i * np_ + j)] = load(w + j * sw0_ + i * sw1_, t_);
      bias_[(size_t)j] = load(b + j * sb_, t_);
    }
  }
  void run(const std::vector<uint8_t*>& p, const Threads& th) override {
    uint8_t* const out = p[0];
    const uint8_t* const in = p[1];
    const int64_t rows = rows_.count();
    const int64_t rowBlocks = (rows + 3) / 4, colBlocks = np_ / kCols;
    auto body = [&](int64_t lo, int64_t hi) {
      for (int64_t item = lo; item < hi; ++item) {
        const int64_t rb = item / colBlocks, cb = item % colBlocks;
        const int64_t r0 = rb * 4, nr = std::min<int64_t>(4, rows - r0);
        const uint8_t* x[4];
        uint8_t* y[4];
        for (int64_t i = 0; i < nr; ++i) {
          int64_t off[2];
          rows_.at(r0 + i, off);   // row r0 + i of x and y: element r0 + i of the leading dimensions
          y[i] = out + off[0];
          x[i] = in + off[1];
        }
        if (nr == 4) {
          if (t_ == DType::F32) block<false, 4>(x, y, cb * kCols);
          else block<true, 4>(x, y, cb * kCols);
        } else {
          for (int64_t i = 0; i < nr; ++i) {
            if (t_ == DType::F32) block<false, 1>(x + i, y + i, cb * kCols);
            else block<true, 1>(x + i, y + i, cb * kCols);
          }
        }
      }
    };
    parallelFor(th, rowBlocks * colBlocks, (uint64_t)(rows * k_ * n_) * 2, body);
  }

 private:
  template <bool HALF, int ROWS>
  void block(const uint8_t* const* x, uint8_t* const* y, int64_t c0) const {
    float32x4_t acc[ROWS][4];
    for (int i = 0; i < ROWS; ++i)
      for (int j = 0; j < 4; ++j) acc[i][j] = vld1q_f32(&bias_[(size_t)(c0 + 4 * j)]);
    const float* w = &wt_[(size_t)c0];
    for (int64_t q = 0; q < k_; ++q, w += np_) {
      float32x4_t wv[4];
      for (int j = 0; j < 4; ++j) wv[j] = vld1q_f32(w + 4 * j);
      for (int i = 0; i < ROWS; ++i) {
        float xv;
        if (HALF) {
          f16 h;
          std::memcpy(&h, x[i] + q * 2, 2);
          xv = (float)h;
        } else {
          std::memcpy(&xv, x[i] + q * 4, 4);
        }
        const float32x4_t xs = vdupq_n_f32(xv);
        for (int j = 0; j < 4; ++j) {
          if (HALF) acc[i][j] = vcvt_f32_f16(vcvt_f16_f32(vfmaq_f32(acc[i][j], wv[j], xs)));   // exact product: fma == add
          else acc[i][j] = vaddq_f32(acc[i][j], vmulq_f32(wv[j], xs));
        }
      }
    }
    const int64_t cols = std::min<int64_t>(kCols, n_ - c0);
    for (int i = 0; i < ROWS; ++i) {
      float tmp[kCols];
      for (int j = 0; j < 4; ++j) vst1q_f32(tmp + 4 * j, acc[i][j]);
      for (int64_t j = 0; j < cols; ++j) store(y[i] + (c0 + j) * (HALF ? 2 : 4), HALF ? DType::F16 : DType::F32, tmp[j]);
    }
  }

  DType t_;
  Rows<2> rows_;   // out, in: the rows of x and y
  int64_t k_, n_, np_ = 0;
  int64_t sw0_, sw1_, sb_;
  std::vector<float> wt_, bias_;
};

}  // namespace

std::unique_ptr<CpuKernel> makeLinear(const CpuOperands& o, std::string* why) {
  // (out, in, weight [n, k], bias [n])
  if (!(*why = shapeOf(o, 4, 0)).empty()) return nullptr;
  const TensorDesc &out = o.tensors[0], &in = o.tensors[1], &w = o.tensors[2], &b = o.tensors[3];
  const DType t = in.dtype;
  if (t != DType::F32 && t != DType::F16) return *why = "is not over f32 or f16", nullptr;
  if (out.dtype != t || w.dtype != t || b.dtype != t) return *why = "mixes element types", nullptr;
  if (!w.constant || !b.constant) return *why = "has a weight or bias that is not a constant of the model", nullptr;
  if (w.rank != 2 || b.rank != 1 || in.rank < 1 || out.rank != in.rank) return *why = "has operands of other ranks", nullptr;
  const int r = in.rank;
  const int64_t k = in.dims[r - 1], n = w.dims[0];
  if (w.dims[1] != k || b.dims[0] != n || out.dims[r - 1] != n) return *why = "has operands of mismatched sizes", nullptr;
  for (int d = 0; d + 1 < r; ++d)
    if (out.dims[d] != in.dims[d]) return *why = "has operands of mismatched sizes", nullptr;
  const int64_t e = (int64_t)dtypeSize(t);
  if (in.strides[r - 1] != e || out.strides[r - 1] != e) return *why = "has rows that are not contiguous", nullptr;
  if (!(*why = disjointFrom(o, 0, {1, 2, 3})).empty()) return nullptr;
  Rows<2> rows;
  const int64_t* st[2] = {out.strides, in.strides};
  if (!rows.init(r - 1, in.dims, st)) return *why = "layout", nullptr;
  return std::make_unique<Linear>(t, rows, k, n, w.strides[0], w.strides[1], b.strides[0]);
}

namespace {

// ---------------------------------------------------------------- quant::BlockQuantize

// Per row: s = max|x| * (1 / 127) + 2^-128, q = round_half_even(x / s).
class BlockQuantize : public CpuKernel {
 public:
  BlockQuantize(const Rows<3>& rows, int64_t k, int64_t block, int64_t ss)
      : rows_(rows), k_(k), block_(block), ss_(ss) {}
  void run(const std::vector<uint8_t*>& p, const Threads& th) override {
    // p: q, scales, x
    auto body = [&](int64_t lo, int64_t hi) {
      for (int64_t r = lo; r < hi; ++r) {
        int64_t off[3];
        rows_.at(r, off);   // row r: element r of the leading dimensions
        int8_t* q = reinterpret_cast<int8_t*>(p[0] + off[0]);
        uint8_t* s = p[1] + off[1];
        const float* x = reinterpret_cast<const float*>(p[2] + off[2]);
        for (int64_t b0 = 0; b0 < k_; b0 += block_) one(x + b0, q + b0, s + (b0 / block_) * ss_);
      }
    };
    parallelFor(th, rows_.count(), (uint64_t)rows_.count() * k_ * 5, body);
  }

 private:
  void one(const float* x, int8_t* q, uint8_t* sp) const {
    const int64_t n = block_;
    float amax = 0.0f;
    int64_t i = 0;
    float32x4_t vm = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(x + i)));
    amax = vmaxvq_f32(vm);
    for (; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float s = amax * (1.0f / 127.0f) + 0x1p-128f;
    std::memcpy(sp, &s, 4);
    const float32x4_t vs = vdupq_n_f32(s);
    i = 0;
    for (; i + 8 <= n; i += 8) {
      const int32x4_t a = vcvtnq_s32_f32(vdivq_f32(vld1q_f32(x + i), vs));
      const int32x4_t b = vcvtnq_s32_f32(vdivq_f32(vld1q_f32(x + i + 4), vs));
      const int16x8_t h = vcombine_s16(vqmovn_s32(a), vqmovn_s32(b));
      vst1_s8(q + i, vqmovn_s16(h));
    }
    for (; i < n; ++i) q[i] = (int8_t)std::clamp<long>(std::lrintf(x[i] / s), -128, 127);
  }
  Rows<3> rows_;   // q, scales, x: the rows of the innermost axis
  int64_t k_, block_, ss_;
};

}  // namespace

std::unique_ptr<CpuKernel> makeBlockQuantize(const CpuOperands& o, std::string* why) {
  // (q, scales, x; int64_t block)
  if (!(*why = shapeOf(o, 3, 1)).empty()) return nullptr;
  const TensorDesc &q = o.tensors[0], &s = o.tensors[1], &x = o.tensors[2];
  int64_t block = 0;
  if (!attrI64(o.attrs[0], &block)) return *why = "attribute is not an int64_t", nullptr;
  if (x.dtype != DType::F32 || q.dtype != DType::S8 || s.dtype != DType::F32) return *why = "is not f32 -> s8 with f32 scales", nullptr;
  const int r = x.rank;
  if (r < 1 || !sameDims(q, x) || s.rank != r) return *why = "has operands of other shapes", nullptr;
  const int64_t k = x.dims[r - 1];
  // The vendor's kernel takes one block per row only (it refuses shorter blocks).
  if (block != k) return *why = "has blocks shorter than a row", nullptr;
  for (int d = 0; d + 1 < r; ++d)
    if (s.dims[d] != x.dims[d]) return *why = "has scales of another shape", nullptr;
  if (s.dims[r - 1] != k / block) return *why = "has scales of another shape", nullptr;
  if (x.strides[r - 1] != 4 || q.strides[r - 1] != 1) return *why = "has rows that are not contiguous", nullptr;
  if (!(*why = disjointFrom(o, 0, {1, 2})).empty() || !(*why = disjointFrom(o, 1, {2})).empty()) return nullptr;
  Rows<3> rows;
  const int64_t* st[3] = {q.strides, s.strides, x.strides};
  if (!rows.init(r - 1, x.dims, st)) return *why = "layout", nullptr;
  return std::make_unique<BlockQuantize>(rows, k, block, s.strides[r - 1]);
}

namespace {

// ---------------------------------------------------------------- native::BlockQuantizedTransRhsMatmul

// y[m, n] = float(sum_k l[m, k] * r[n, k]) * (sl[m] * sr[n]); the integer sum is exact, so its
// order is free: four rows of each side at a time, 16 products per dot-product instruction.
class BlockQuantizedMatmul : public CpuKernel {
 public:
  BlockQuantizedMatmul(int64_t m, int64_t n, int64_t k, int64_t so, int64_t sl, int64_t sr, int64_t ssl, int64_t ssr)
      : m_(m), n_(n), k_(k), so_(so), sl_(sl), sr_(sr), ssl_(ssl), ssr_(ssr) {}
  void run(const std::vector<uint8_t*>& p, const Threads& th) override {
    // p: out, lhs, rhs, lhs scales, rhs scales
    const int64_t mb = (m_ + 3) / 4, nb = (n_ + 3) / 4;
    auto body = [&](int64_t lo, int64_t hi) {
      for (int64_t item = lo; item < hi; ++item) tile(p, (item % mb) * 4, (item / mb) * 4);
    };
    parallelFor(th, mb * nb, (uint64_t)(m_ * n_) * (uint64_t)k_, body);
  }

 private:
  void tile(const std::vector<uint8_t*>& p, int64_t m0, int64_t n0) const {
    const int rm = (int)std::min<int64_t>(4, m_ - m0), rn = (int)std::min<int64_t>(4, n_ - n0);
    const int8_t* a[4];
    const int8_t* b[4];
    for (int i = 0; i < 4; ++i) a[i] = reinterpret_cast<const int8_t*>(p[1] + (m0 + std::min(i, rm - 1)) * sl_);
    for (int j = 0; j < 4; ++j) b[j] = reinterpret_cast<const int8_t*>(p[2] + (n0 + std::min(j, rn - 1)) * sr_);
    int32x4_t acc[4][4];
    for (auto& row : acc)
      for (auto& v : row) v = vdupq_n_s32(0);
    int64_t q = 0;
    for (; q + 16 <= k_; q += 16) {
      int8x16_t av[4], bv[4];
      for (int i = 0; i < 4; ++i) av[i] = vld1q_s8(a[i] + q);
      for (int j = 0; j < 4; ++j) bv[j] = vld1q_s8(b[j] + q);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = vdotq_s32(acc[i][j], av[i], bv[j]);
    }
    for (int i = 0; i < rm; ++i) {
      float sl;
      std::memcpy(&sl, p[3] + (m0 + i) * ssl_, 4);
      float* y = reinterpret_cast<float*>(p[0] + (m0 + i) * so_);
      for (int j = 0; j < rn; ++j) {
        int32_t s = vaddvq_s32(acc[i][j]);
        for (int64_t t = q; t < k_; ++t) s += (int32_t)a[i][t] * (int32_t)b[j][t];
        float sr;
        std::memcpy(&sr, p[4] + (n0 + j) * ssr_, 4);
        y[n0 + j] = (float)s * (sl * sr);
      }
    }
  }
  int64_t m_, n_, k_;
  int64_t so_, sl_, sr_, ssl_, ssr_;   // row strides: out, lhs, rhs, lhs scales, rhs scales
};

}  // namespace

std::unique_ptr<CpuKernel> makeBlockQuantizedMatmul(const CpuOperands& o, std::string* why) {
  // (out [m, n], lhs [m, k] s8, rhs [n, k] s8, lhs scales [m, 1], rhs scales [n, 1])
  if (!(*why = shapeOf(o, 5, 0)).empty()) return nullptr;
  const TensorDesc &out = o.tensors[0], &l = o.tensors[1], &r = o.tensors[2], &sl = o.tensors[3], &sr = o.tensors[4];
  if (out.dtype != DType::F32 || l.dtype != DType::S8 || r.dtype != DType::S8 || sl.dtype != DType::F32 ||
      sr.dtype != DType::F32)
    return *why = "is not s8 x s8 -> f32 with f32 scales", nullptr;
  if (out.rank != 2 || l.rank != 2 || r.rank != 2 || sl.rank != 2 || sr.rank != 2) return *why = "has operands that are not matrices", nullptr;
  const int64_t m = l.dims[0], k = l.dims[1], n = r.dims[0];
  if (r.dims[1] != k || out.dims[0] != m || out.dims[1] != n) return *why = "has operands of mismatched sizes", nullptr;
  // One block per row: the only layout the vendor's kernel was compared on.
  if (sl.dims[0] != m || sl.dims[1] != 1 || sr.dims[0] != n || sr.dims[1] != 1) return *why = "has more than one block per row", nullptr;
  if (l.strides[1] != 1 || r.strides[1] != 1 || out.strides[1] != 4) return *why = "has rows that are not contiguous", nullptr;
  if (k >= (int64_t(1) << 31) / (128 * 128)) return *why = "has rows too long for an exact 32-bit sum", nullptr;
  if (!(*why = disjointFrom(o, 0, {1, 2, 3, 4})).empty()) return nullptr;
  return std::make_unique<BlockQuantizedMatmul>(m, n, k, out.strides[0], l.strides[0], r.strides[0], sl.strides[0], sr.strides[0]);
}

}  // namespace detail
}  // namespace bpurt
