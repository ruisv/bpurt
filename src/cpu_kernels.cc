// CPU kernels — see cpu_kernels.h for what each computes and why exactly so.
#include "cpu_kernels.h"

#include <arm_neon.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#include "cpu/worker_pool.h"

namespace bpurt {
namespace detail {

uint64_t spanOf(const TensorDesc& t) {
  const uint64_t e = dtypeSize(t.dtype);
  uint64_t last = 0;
  for (int d = 0; d < t.rank; ++d) {
    if (t.dims[d] <= 0) return 0;
    last += (uint64_t)(t.dims[d] - 1) * (uint64_t)t.strides[d];
  }
  return last + e;
}

namespace {

// ---------------------------------------------------------------- walking strided tensors

// N tensors of one shape, each with its own byte strides, walked row by row: every dimension
// that all of them step over contiguously is folded into the one inside it, dimensions of size
// 1 are dropped, and what is left is numbered as rows of inner() elements.
template <int N>
class Rows {
 public:
  bool init(int rank, const int64_t* shape, const int64_t* const* strides) {
    if (rank < 0 || rank > kMaxRank) return false;
    int n = 0;
    int64_t dims[kMaxRank];
    int64_t st[N][kMaxRank];
    for (int d = 0; d < rank; ++d) {
      if (shape[d] <= 0) return false;   // empty tensors are refused before this
      if (shape[d] == 1) continue;
      dims[n] = shape[d];
      for (int t = 0; t < N; ++t) st[t][n] = strides[t][d];
      ++n;
    }
    int m = 0;
    for (int d = 0; d < n; ++d) {
      bool merge = m > 0;
      for (int t = 0; t < N && merge; ++t) merge = st_[t][m - 1] == st[t][d] * dims[d];
      if (merge) {
        dims_[m - 1] *= dims[d];
        for (int t = 0; t < N; ++t) st_[t][m - 1] = st[t][d];
      } else {
        dims_[m] = dims[d];
        for (int t = 0; t < N; ++t) st_[t][m] = st[t][d];
        ++m;
      }
    }
    if (m == 0) {
      dims_[0] = 1;
      for (int t = 0; t < N; ++t) st_[t][0] = 0;
      m = 1;
    }
    rank_ = m;
    rows_ = 1;
    for (int d = 0; d + 1 < rank_; ++d) rows_ *= dims_[d];
    return true;
  }
  int64_t rows() const { return rows_; }
  int64_t inner() const { return dims_[rank_ - 1]; }
  int64_t count() const { return rows_ * inner(); }
  int64_t innerStride(int t) const { return st_[t][rank_ - 1]; }

  void offsets(int64_t r, int64_t* off) const {
    for (int t = 0; t < N; ++t) off[t] = 0;
    for (int d = rank_ - 2; d >= 0; --d) {
      const int64_t i = r % dims_[d];
      r /= dims_[d];
      for (int t = 0; t < N; ++t) off[t] += i * st_[t][d];
    }
  }
  // Elements [begin, end) in index order, as runs inside one row: fn(offsets, n).
  template <class Fn>
  void eachSpan(int64_t begin, int64_t end, Fn&& fn) const {
    if (begin >= end) return;
    const int64_t n = inner();
    int64_t r = begin / n, lo = begin % n;
    int64_t idx[kMaxRank] = {};
    int64_t off[N];
    {
      int64_t q = r;
      for (int d = rank_ - 2; d >= 0; --d) {
        idx[d] = q % dims_[d];
        q /= dims_[d];
      }
      offsets(r, off);
    }
    for (int64_t at = begin; at < end;) {
      const int64_t hi = std::min<int64_t>(n, lo + (end - at));
      int64_t o[N];
      for (int t = 0; t < N; ++t) o[t] = off[t] + lo * st_[t][rank_ - 1];
      fn(static_cast<const int64_t*>(o), hi - lo);
      at += hi - lo;
      lo = 0;
      for (int d = rank_ - 2; d >= 0; --d) {   // next row: an odometer over the outer dimensions
        for (int t = 0; t < N; ++t) off[t] += st_[t][d];
        if (++idx[d] < dims_[d]) break;
        for (int t = 0; t < N; ++t) off[t] -= idx[d] * st_[t][d];
        idx[d] = 0;
      }
    }
  }

 private:
  int rank_ = 1;
  int64_t dims_[kMaxRank] = {1};
  int64_t st_[N][kMaxRank] = {};
  int64_t rows_ = 1;
};

// ---------------------------------------------------------------- threads

// Below this many bytes moved, a second core costs more than it brings.
constexpr uint64_t kParallelBytes = 1 << 20;

// fn(begin, end) over [0, n), split across the pool when the work is large enough and the
// pool is free, else on this thread. fn must not throw.
template <class Fn>
void parallelFor(const Threads& th, int64_t n, uint64_t bytes, Fn& fn) {
  if (n <= 0) return;
  if (th.pool && th.count > 1 && n > 1 && bytes >= kParallelBytes) {
    struct Split {
      int64_t n, per;
      Fn* fn;
    };
    const int64_t chunks = std::min<int64_t>(n, th.count * 4);
    Split s{n, (n + chunks - 1) / chunks, &fn};
    const auto job = [](void* arg, uint32_t i) {
      const Split& p = *static_cast<const Split*>(arg);
      const int64_t b = int64_t(i) * p.per, e = std::min(p.n, b + p.per);
      if (b < e) (*p.fn)(b, e);
    };
    if (th.pool->run(job, &s, uint32_t((n + s.per - 1) / s.per))) return;
  }
  fn(int64_t(0), n);
}

// ---------------------------------------------------------------- operands and attributes

bool sameDims(const TensorDesc& a, const TensorDesc& b) {
  if (a.rank != b.rank) return false;
  for (int d = 0; d < a.rank; ++d)
    if (a.dims[d] != b.dims[d]) return false;
  return true;
}

bool attrArray(const Attr& a, DType t, size_t* n) {
  const size_t e = dtypeSize(t);
  if (a.kind != Attr::kArray || a.dtype != t || a.bytes.size() % e) return false;
  *n = a.bytes.size() / e;
  return true;
}
bool attrF64s(const Attr& a, std::vector<double>* v) {
  size_t n = 0;
  if (!attrArray(a, DType::F64, &n)) return false;
  v->resize(n);
  if (n) std::memcpy(v->data(), a.bytes.data(), n * 8);
  return true;
}
bool attrI64s(const Attr& a, std::vector<int64_t>* v) {
  size_t n = 0;
  if (!attrArray(a, DType::S64, &n)) return false;
  v->resize(n);
  if (n) std::memcpy(v->data(), a.bytes.data(), n * 8);
  return true;
}
bool attrBool(const Attr& a, bool* v) {
  if (a.kind != Attr::kScalar || a.dtype != DType::Bool || a.bytes.size() != 1 || a.bytes[0] > 1) return false;
  *v = a.bytes[0] != 0;
  return true;
}
bool attrI64(const Attr& a, int64_t* v) {
  if (a.kind != Attr::kScalar || a.dtype != DType::S64 || a.bytes.size() != 8) return false;
  std::memcpy(v, a.bytes.data(), 8);
  return true;
}
bool attrF64(const Attr& a, double* v) {
  if (a.kind != Attr::kScalar || a.dtype != DType::F64 || a.bytes.size() != 8) return false;
  std::memcpy(v, a.bytes.data(), 8);
  return true;
}
bool attrStr(const Attr& a, std::string* v) {
  if (a.kind != Attr::kString) return false;
  v->assign(a.bytes.begin(), a.bytes.end());
  return true;
}

// The checks every kernel makes first: how many tensors and attributes, and that no tensor is
// empty or has a negative stride (the kernels walk forward through memory).
std::string shapeOf(const CpuOperands& o, size_t tensors, size_t attrs) {
  if (o.tensors.size() != tensors || o.attrs.size() != attrs)
    return "takes " + std::to_string(o.tensors.size()) + " tensors and " + std::to_string(o.attrs.size()) +
           " attributes, not " + std::to_string(tensors) + " and " + std::to_string(attrs);
  for (const auto& t : o.tensors) {
    if (t.rank > kMaxRank) return "has a tensor of rank " + std::to_string(t.rank);
    for (int d = 0; d < t.rank; ++d) {
      if (t.dims[d] <= 0) return "has an empty tensor";
      if (t.strides[d] < 0) return "has a tensor with a negative stride";
    }
    if (dtypeSize(t.dtype) == 0 || t.dtype == DType::S4x2) return "has a tensor of an element type it cannot take";
  }
  return {};
}
std::string disjointFrom(const CpuOperands& o, size_t out, std::initializer_list<size_t> ins) {
  for (size_t i : ins)
    if (o.overlap[out][i]) return "writes over one of its inputs";
  return {};
}

// ---------------------------------------------------------------- quant::quantize

class Quantize : public CpuKernel {
 public:
  Quantize(const Rows<2>& rows, float mul) : rows_(rows), mul_(mul) {}
  void run(const std::vector<uint8_t*>& p, const Threads& th) override {
    uint8_t* const out = p[0];
    const uint8_t* const in = p[1];
    const bool contiguous = rows_.inner() == 1 || (rows_.innerStride(0) == 2 && rows_.innerStride(1) == 4);
    const float mul = mul_;
    const int64_t so = rows_.innerStride(0), si = rows_.innerStride(1);
    auto body = [&](int64_t b, int64_t e) {
      rows_.eachSpan(b, e, [&](const int64_t* off, int64_t n) {
        int16_t* y = reinterpret_cast<int16_t*>(out + off[0]);
        const float* x = reinterpret_cast<const float*>(in + off[1]);
        if (contiguous) {
          row(x, y, (size_t)n, mul);
        } else {
          for (int64_t i = 0; i < n; ++i)
            *reinterpret_cast<int16_t*>(out + off[0] + i * so) = one(*reinterpret_cast<const float*>(in + off[1] + i * si), mul);
        }
      });
    };
    parallelFor(th, rows_.count(), (uint64_t)rows_.count() * 6, body);
  }
  // saturate_s16(round_half_even(x * mul)); NaN -> 0
  static int16_t one(float x, float mul) { return vqmovns_s32(vcvtns_s32_f32(x * mul)); }
  static void row(const float* x, int16_t* y, size_t n, float mul) {
    const float32x4_t m = vdupq_n_f32(mul);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
      const int32x4_t a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), m));
      const int32x4_t b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), m));
      const int32x4_t c = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), m));
      const int32x4_t d = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), m));
      vst1q_s16(y + i, vcombine_s16(vqmovn_s32(a), vqmovn_s32(b)));
      vst1q_s16(y + i + 8, vcombine_s16(vqmovn_s32(c), vqmovn_s32(d)));
    }
    for (; i + 4 <= n; i += 4) vst1_s16(y + i, vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), m))));
    for (; i < n; ++i) y[i] = one(x[i], mul);
  }

 private:
  Rows<2> rows_;
  float mul_;
};

std::unique_ptr<CpuKernel> makeQuantize(const CpuOperands& o, std::string* why) {
  // (out, in; double[] scales, int64_t[] zero points, bool has axis, int64_t axis, bool narrow range)
  if (!(*why = shapeOf(o, 2, 5)).empty()) return nullptr;
  const TensorDesc &out = o.tensors[0], &in = o.tensors[1];
  std::vector<double> scales;
  std::vector<int64_t> zeros;
  bool hasAxis = true, narrow = true;
  int64_t axis = 0;
  if (!attrF64s(o.attrs[0], &scales) || !attrI64s(o.attrs[1], &zeros) || !attrBool(o.attrs[2], &hasAxis) ||
      !attrI64(o.attrs[3], &axis) || !attrBool(o.attrs[4], &narrow))
    return *why = "attributes are not (double[], int64_t[], bool, int64_t, bool)", nullptr;
  if (out.dtype != DType::S16 || in.dtype != DType::F32) return *why = "is not f32 -> s16", nullptr;
  if (hasAxis || scales.size() != 1 || zeros.size() != 1) return *why = "has more than one scale", nullptr;
  if (zeros[0] != 0) return *why = "has a zero point", nullptr;
  if (narrow) return *why = "asks for the narrow range", nullptr;
  if (!(std::isfinite(scales[0]) && scales[0] > 0)) return *why = "has a scale that is not a positive number", nullptr;
  if (!sameDims(out, in)) return *why = "changes the shape", nullptr;
  if (!(*why = disjointFrom(o, 0, {1})).empty()) return nullptr;
  Rows<2> rows;
  const int64_t* st[2] = {out.strides, in.strides};
  if (!rows.init(out.rank, out.dims, st)) return *why = "layout", nullptr;
  // The reciprocal in double, rounded to float once; a float product after that.
  return std::make_unique<Quantize>(rows, static_cast<float>(1.0 / scales[0]));
}

// ---------------------------------------------------------------- quant::dequantize

// y = float(x) * scale, x s16 or s32, `rows` over (out, in).
template <class T>
void dequantizeSpan(const uint8_t* in, int64_t si, uint8_t* out, int64_t so, int64_t n, float scale) {
  if (si == (int64_t)sizeof(T) && so == 4) {
    const T* x = reinterpret_cast<const T*>(in);
    float* y = reinterpret_cast<float*>(out);
    const float32x4_t s = vdupq_n_f32(scale);
    int64_t i = 0;
    if (sizeof(T) == 2) {
      for (; i + 8 <= n; i += 8) {
        const int16x8_t v = vld1q_s16(reinterpret_cast<const int16_t*>(x) + i);
        vst1q_f32(y + i, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), s));
        vst1q_f32(y + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(v)), s));
      }
    } else {
      for (; i + 4 <= n; i += 4)
        vst1q_f32(y + i, vmulq_f32(vcvtq_f32_s32(vld1q_s32(reinterpret_cast<const int32_t*>(x) + i)), s));
    }
    for (; i < n; ++i) y[i] = static_cast<float>(x[i]) * scale;
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    T v;
    std::memcpy(&v, in + i * si, sizeof v);
    const float r = static_cast<float>(v) * scale;
    std::memcpy(out + i * so, &r, 4);
  }
}

class Dequantize : public CpuKernel {
 public:
  // axis < 0: one scale. Otherwise one per index along `axis`, which `rows` leaves out: each
  // index along it is a sub-tensor of its own, `axisStride` bytes from the previous.
  Dequantize(DType in, const Rows<2>& rows, std::vector<float> scales, int64_t axisOut, int64_t axisIn)
      : in_(in), rows_(rows), scales_(std::move(scales)), axisOut_(axisOut), axisIn_(axisIn) {}
  void run(const std::vector<uint8_t*>& p, const Threads& th) override {
    uint8_t* const out = p[0];
    const uint8_t* const in = p[1];
    const int64_t per = rows_.count(), parts = (int64_t)scales_.size();
    const int64_t so = rows_.innerStride(0), si = rows_.innerStride(1);
    auto body = [&](int64_t b, int64_t e) {
      for (int64_t a = b / per; a < parts && a * per < e; ++a) {
        const int64_t lo = std::max(b, a * per) - a * per, hi = std::min(e, (a + 1) * per) - a * per;
        uint8_t* o = out + a * axisOut_;
        const uint8_t* x = in + a * axisIn_;
        const float s = scales_[a];
        rows_.eachSpan(lo, hi, [&](const int64_t* off, int64_t n) {
          if (in_ == DType::S16) dequantizeSpan<int16_t>(x + off[1], si, o + off[0], so, n, s);
          else dequantizeSpan<int32_t>(x + off[1], si, o + off[0], so, n, s);
        });
      }
    };
    parallelFor(th, per * parts, (uint64_t)(per * parts) * 6, body);
  }

 private:
  DType in_;
  Rows<2> rows_;
  std::vector<float> scales_;
  int64_t axisOut_, axisIn_;
};

// Per axis with the channels innermost and contiguous on both sides (yolov8's outputs): rows
// of `c` values, each with its own scale.
class DequantizeChannels : public CpuKernel {
 public:
  DequantizeChannels(const Rows<2>& outer, std::vector<float> scales) : outer_(outer), scales_(std::move(scales)) {}
  void run(const std::vector<uint8_t*>& p, const Threads& th) override {
    uint8_t* const out = p[0];
    const uint8_t* const in = p[1];
    const int64_t c = (int64_t)scales_.size();
    const float* s = scales_.data();
    auto body = [&](int64_t b, int64_t e) {
      outer_.eachSpan(b, e, [&](const int64_t* off, int64_t n) {
        for (int64_t r = 0; r < n; ++r) {
          const int32_t* x = reinterpret_cast<const int32_t*>(in + off[1] + r * outer_.innerStride(1));
          float* y = reinterpret_cast<float*>(out + off[0] + r * outer_.innerStride(0));
          int64_t i = 0;
          for (; i + 4 <= c; i += 4) vst1q_f32(y + i, vmulq_f32(vcvtq_f32_s32(vld1q_s32(x + i)), vld1q_f32(s + i)));
          for (; i < c; ++i) y[i] = static_cast<float>(x[i]) * s[i];
        }
      });
    };
    parallelFor(th, outer_.count(), (uint64_t)(outer_.count() * c) * 8, body);
  }

 private:
  Rows<2> outer_;   // over every dimension but the channels; one "element" is a row of channels
  std::vector<float> scales_;
};

std::unique_ptr<CpuKernel> makeDequantize(const CpuOperands& o, std::string* why) {
  // (out, in; double[] scales, int64_t[] zero points, bool has axis, int64_t axis)
  if (!(*why = shapeOf(o, 2, 4)).empty()) return nullptr;
  const TensorDesc &out = o.tensors[0], &in = o.tensors[1];
  std::vector<double> scales;
  std::vector<int64_t> zeros;
  bool hasAxis = false;
  int64_t axis = 0;
  if (!attrF64s(o.attrs[0], &scales) || !attrI64s(o.attrs[1], &zeros) || !attrBool(o.attrs[2], &hasAxis) ||
      !attrI64(o.attrs[3], &axis))
    return *why = "attributes are not (double[], int64_t[], bool, int64_t)", nullptr;
  if (out.dtype != DType::F32 || (in.dtype != DType::S16 && in.dtype != DType::S32)) return *why = "is not s16 / s32 -> f32", nullptr;
  if (!sameDims(out, in)) return *why = "changes the shape", nullptr;
  if (!(*why = disjointFrom(o, 0, {1})).empty()) return nullptr;
  for (int64_t z : zeros)
    if (z != 0) return *why = "has a zero point", nullptr;
  for (double s : scales)
    if (!std::isfinite(s)) return *why = "has a scale that is not a number", nullptr;
  std::vector<float> fs(scales.begin(), scales.end());   // each rounded to float once
  if (!hasAxis) {
    if (scales.size() != 1 || zeros.size() != 1) return *why = "has several scales but no axis", nullptr;
    Rows<2> rows;
    const int64_t* st[2] = {out.strides, in.strides};
    if (!rows.init(out.rank, out.dims, st)) return *why = "layout", nullptr;
    return std::make_unique<Dequantize>(in.dtype, rows, fs, 0, 0);
  }
  if (axis < 0 || axis >= out.rank) return *why = "has its axis out of range", nullptr;
  if ((int64_t)scales.size() != out.dims[axis] || zeros.size() != scales.size())
    return *why = "does not have one scale and zero point per index of its axis", nullptr;
  // Channels innermost and contiguous: a NEON row per pixel.
  if (axis == out.rank - 1 && in.dtype == DType::S32 && out.strides[axis] == 4 && in.strides[axis] == 4) {
    Rows<2> outer;
    const int64_t* st[2] = {out.strides, in.strides};
    if (!outer.init(out.rank - 1, out.dims, st)) return *why = "layout", nullptr;
    return std::make_unique<DequantizeChannels>(outer, fs);
  }
  TensorDesc so = out, si = in;   // the axis taken out
  so.dims[axis] = si.dims[axis] = 1;
  Rows<2> rows;
  const int64_t* st[2] = {so.strides, si.strides};
  if (!rows.init(out.rank, so.dims, st)) return *why = "layout", nullptr;
  return std::make_unique<Dequantize>(in.dtype, rows, fs, out.strides[axis], in.strides[axis]);
}

// ---------------------------------------------------------------- native::Cast

enum class CastKind { F32ToS32, Widen, WrapS64ToS32, WrapS64ToS8, SatS64ToS32, SatS64ToS8 };

class Cast : public CpuKernel {
 public:
  Cast(CastKind k, DType in, const Rows<2>& rows) : k_(k), in_(in), rows_(rows) {}
  void run(const std::vector<uint8_t*>& p, const Threads& th) override {
    uint8_t* const out = p[0];
    const uint8_t* const in = p[1];
    const int64_t so = rows_.innerStride(0), si = rows_.innerStride(1);
    auto body = [&](int64_t b, int64_t e) {
      rows_.eachSpan(b, e, [&](const int64_t* off, int64_t n) {
        uint8_t* y = out + off[0];
        const uint8_t* x = in + off[1];
        for (int64_t i = 0; i < n; ++i, y += so, x += si) one(x, y);
      });
    };
    parallelFor(th, rows_.count(), (uint64_t)rows_.count() * 12, body);
  }

 private:
  template <class T>
  static T get(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
  }
  template <class T>
  static void put(uint8_t* p, T v) {
    std::memcpy(p, &v, sizeof v);
  }
  static int64_t widened(DType t, const uint8_t* p) {
    switch (t) {
      case DType::S8: return get<int8_t>(p);
      case DType::S16: return get<int16_t>(p);
      default: return get<int32_t>(p);
    }
  }
  void one(const uint8_t* x, uint8_t* y) const {
    switch (k_) {
      case CastKind::F32ToS32: put<int32_t>(y, vcvts_s32_f32(get<float>(x))); break;   // FCVTZS
      case CastKind::Widen: put<int64_t>(y, widened(in_, x)); break;
      case CastKind::WrapS64ToS32: put<int32_t>(y, (int32_t)(uint32_t)get<uint64_t>(x)); break;
      case CastKind::WrapS64ToS8: put<int8_t>(y, (int8_t)(uint8_t)get<uint64_t>(x)); break;
      case CastKind::SatS64ToS32: put<int32_t>(y, (int32_t)std::clamp<int64_t>(get<int64_t>(x), INT32_MIN, INT32_MAX)); break;
      case CastKind::SatS64ToS8: put<int8_t>(y, (int8_t)std::clamp<int64_t>(get<int64_t>(x), INT8_MIN, INT8_MAX)); break;
    }
  }
  CastKind k_;
  DType in_;
  Rows<2> rows_;
};

std::unique_ptr<CpuKernel> makeCast(const CpuOperands& o, std::string* why) {
  // (out, in; bool saturate)
  if (!(*why = shapeOf(o, 2, 1)).empty()) return nullptr;
  const TensorDesc &out = o.tensors[0], &in = o.tensors[1];
  bool sat = false;
  if (!attrBool(o.attrs[0], &sat)) return *why = "attribute is not a bool", nullptr;
  if (!sameDims(out, in)) return *why = "changes the shape", nullptr;
  if (!(*why = disjointFrom(o, 0, {1})).empty()) return nullptr;
  CastKind k;
  if (in.dtype == DType::F32 && out.dtype == DType::S32) k = CastKind::F32ToS32;   // the same either way
  else if ((in.dtype == DType::S8 || in.dtype == DType::S32) && out.dtype == DType::S64) k = CastKind::Widen;
  else if (in.dtype == DType::S64 && out.dtype == DType::S32) k = sat ? CastKind::SatS64ToS32 : CastKind::WrapS64ToS32;
  else if (in.dtype == DType::S64 && out.dtype == DType::S8) k = sat ? CastKind::SatS64ToS8 : CastKind::WrapS64ToS8;
  else return *why = std::string("from ") + dtypeName(in.dtype) + " to " + dtypeName(out.dtype) + " is not one it knows", nullptr;
  Rows<2> rows;
  const int64_t* st[2] = {out.strides, in.strides};
  if (!rows.init(out.rank, out.dims, st)) return *why = "layout", nullptr;
  return std::make_unique<Cast>(k, in.dtype, rows);
}

// ---------------------------------------------------------------- native::ReduceSum

class ReduceSum : public CpuKernel {
 public:
  ReduceSum(const Rows<2>& outer, int64_t n, int64_t stride) : outer_(outer), n_(n), stride_(stride) {}
  void run(const std::vector<uint8_t*>& p, const Threads& th) override {
    uint8_t* const out = p[0];
    const uint8_t* const in = p[1];
    const int64_t n = n_, st = stride_;
    auto body = [&](int64_t b, int64_t e) {
      outer_.eachSpan(b, e, [&](const int64_t* off, int64_t m) {
        for (int64_t r = 0; r < m; ++r) {
          const uint8_t* x = in + off[1] + r * outer_.innerStride(1);
          float s[6] = {0, 0, 0, 0, 0, 0};
          for (int64_t i = 0; i < n; ++i) {
            int64_t v;
            std::memcpy(&v, x + i * st, 8);
            s[i % 6] += (float)v;
          }
          const float t = (s[0] + (s[2] + s[4])) + (s[1] + (s[3] + s[5]));
          const int64_t y = vcvtd_s64_f64((double)t);   // FCVTZS: truncates, saturates
          std::memcpy(out + off[0] + r * outer_.innerStride(0), &y, 8);
        }
      });
    };
    parallelFor(th, outer_.count(), (uint64_t)(outer_.count() * n) * 8, body);
  }

 private:
  Rows<2> outer_;   // over the dimensions kept
  int64_t n_, stride_;
};

std::unique_ptr<CpuKernel> makeReduceSum(const CpuOperands& o, std::string* why) {
  // (out, in; int64_t[] axes, bool keep dims)
  if (!(*why = shapeOf(o, 2, 2)).empty()) return nullptr;
  const TensorDesc &out = o.tensors[0], &in = o.tensors[1];
  std::vector<int64_t> axes;
  bool keep = false;
  if (!attrI64s(o.attrs[0], &axes) || !attrBool(o.attrs[1], &keep))
    return *why = "attributes are not (int64_t[], bool)", nullptr;
  if (out.dtype != DType::S64 || in.dtype != DType::S64) return *why = "is not over s64", nullptr;
  if (in.rank < 1 || axes.size() != 1 || (axes[0] != in.rank - 1 && axes[0] != -1))
    return *why = "does not sum over the innermost dimension alone", nullptr;
  if (!(*why = disjointFrom(o, 0, {1})).empty()) return nullptr;
  const int r = in.rank;
  if (out.rank != (keep ? r : r - 1) || (keep && out.dims[r - 1] != 1)) return *why = "has an output of another shape", nullptr;
  for (int d = 0; d + 1 < r; ++d)
    if (out.dims[d] != in.dims[d]) return *why = "has an output of another shape", nullptr;
  Rows<2> outer;
  const int64_t* st[2] = {out.strides, in.strides};
  if (!outer.init(r - 1, in.dims, st)) return *why = "layout", nullptr;
  return std::make_unique<ReduceSum>(outer, in.dims[r - 1], in.strides[r - 1]);
}

// ---------------------------------------------------------------- native::Softmax

// The exponential of the vendor's vectorised Softmax: Cephes' single-precision exp in four
// lanes, every multiply and add rounded on its own. x is clamped to +-88.376; the result is
// 2^n * p(r) with n = floor(x * log2(e) + 0.5) and r = x - n * ln 2 in two steps.
inline float32x4_t expLanes(float32x4_t x) {
  x = vminq_f32(x, vdupq_n_f32(88.3762626647949f));
  x = vmaxq_f32(x, vdupq_n_f32(-88.3762626647949f));
  float32x4_t fx = vaddq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)), vdupq_n_f32(0.5f));
  const float32x4_t t = vcvtq_f32_s32(vcvtq_s32_f32(fx));   // truncated; one less where that rounded up
  fx = vsubq_f32(t, vreinterpretq_f32_u32(vandq_u32(vcgtq_f32(t, fx), vreinterpretq_u32_f32(vdupq_n_f32(1.f)))));
  x = vsubq_f32(x, vmulq_f32(fx, vdupq_n_f32(0.693359375f)));
  x = vsubq_f32(x, vmulq_f32(fx, vdupq_n_f32(-2.12194440e-4f)));
  const float32x4_t z = vmulq_f32(x, x);
  float32x4_t y = vmulq_f32(vdupq_n_f32(1.9875691500E-4f), x);
  y = vmulq_f32(vaddq_f32(y, vdupq_n_f32(1.3981999507E-3f)), x);
  y = vmulq_f32(vaddq_f32(y, vdupq_n_f32(8.3334519073E-3f)), x);
  y = vmulq_f32(vaddq_f32(y, vdupq_n_f32(4.1665795894E-2f)), x);
  y = vmulq_f32(vaddq_f32(y, vdupq_n_f32(1.6666665459E-1f)), x);
  y = vaddq_f32(y, vdupq_n_f32(5.0000001201E-1f));
  y = vaddq_f32(vaddq_f32(vmulq_f32(y, z), x), vdupq_n_f32(1.f));
  const int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(0x7f)), 23);
  return vmulq_f32(y, vreinterpretq_f32_s32(e));
}

// The vendor runtime takes its vectorised kernel for this operator. A row of n >= 4 values:
//   m = max; the first n & ~3 values: e = expLanes(x - m), summed in four float lanes (lane
//   i % 4) combined as (l0 + l1) + (l2 + l3); the rest: e = expf(x - m), added one by one;
//   the first part's outputs e * (1 / s), the rest's expf(x - m) / s.
// Shorter rows: e = expf(x - m), summed in order, e / s.
class Softmax : public CpuKernel {
 public:
  Softmax(const Rows<2>& outer, int64_t n) : outer_(outer), n_(n) {}
  void run(const std::vector<uint8_t*>& p, const Threads& th) override {
    uint8_t* const out = p[0];
    const uint8_t* const in = p[1];
    auto body = [&](int64_t b, int64_t e) {
      outer_.eachSpan(b, e, [&](const int64_t* off, int64_t m) {
        for (int64_t r = 0; r < m; ++r)
          row(reinterpret_cast<const float*>(in + off[1] + r * outer_.innerStride(1)),
              reinterpret_cast<float*>(out + off[0] + r * outer_.innerStride(0)), n_);
      });
    };
    parallelFor(th, outer_.count(), (uint64_t)(outer_.count() * n_) * 16, body);
  }

 private:
  static void row(const float* x, float* y, int64_t n) {
    if (n < 4) {
      float m = x[0];
      for (int64_t i = 1; i < n; ++i) m = std::max(m, x[i]);
      float s = 0;
      for (int64_t i = 0; i < n; ++i) s += (y[i] = expf(x[i] - m));
      for (int64_t i = 0; i < n; ++i) y[i] = y[i] / s;
      return;
    }
    const int64_t v = n & ~int64_t(3);
    float32x4_t vm = vld1q_f32(x);
    for (int64_t i = 4; i < v; i += 4) vm = vmaxq_f32(vm, vld1q_f32(x + i));
    float m = vmaxvq_f32(vm);
    for (int64_t i = v; i < n; ++i) m = std::max(m, x[i]);
    const float32x4_t mm = vdupq_n_f32(m);
    float32x4_t acc = vdupq_n_f32(0.f);
    for (int64_t i = 0; i < v; i += 4) {
      const float32x4_t e = expLanes(vsubq_f32(vld1q_f32(x + i), mm));
      vst1q_f32(y + i, e);
      acc = vaddq_f32(acc, e);
    }
    float s = (vgetq_lane_f32(acc, 0) + vgetq_lane_f32(acc, 1)) + (vgetq_lane_f32(acc, 2) + vgetq_lane_f32(acc, 3));
    for (int64_t i = v; i < n; ++i) s += expf(x[i] - m);
    const float32x4_t rs = vdupq_n_f32(1.f / s);
    for (int64_t i = 0; i < v; i += 4) vst1q_f32(y + i, vmulq_f32(vld1q_f32(y + i), rs));
    for (int64_t i = v; i < n; ++i) y[i] = expf(x[i] - m) / s;
  }
  Rows<2> outer_;
  int64_t n_;
};

std::unique_ptr<CpuKernel> makeSoftmax(const CpuOperands& o, std::string* why) {
  // (out, in; int64_t axis)
  if (!(*why = shapeOf(o, 2, 1)).empty()) return nullptr;
  const TensorDesc &out = o.tensors[0], &in = o.tensors[1];
  int64_t axis = 0;
  if (!attrI64(o.attrs[0], &axis)) return *why = "attribute is not an int64_t", nullptr;
  if (out.dtype != DType::F32 || in.dtype != DType::F32) return *why = "is not over f32", nullptr;
  if (!sameDims(out, in)) return *why = "changes the shape", nullptr;
  if (in.rank < 1 || (axis != in.rank - 1 && axis != -1)) return *why = "is not over the innermost dimension", nullptr;
  if (!(*why = disjointFrom(o, 0, {1})).empty()) return nullptr;
  const int r = in.rank;
  // Only rows of contiguous values were compared with the vendor's kernel.
  if (out.strides[r - 1] != 4 || in.strides[r - 1] != 4) return *why = "has rows that are not contiguous", nullptr;
  Rows<2> outer;
  const int64_t* st[2] = {out.strides, in.strides};
  if (!outer.init(r - 1, in.dims, st)) return *why = "layout", nullptr;
  return std::make_unique<Softmax>(outer, in.dims[r - 1]);
}

// ---------------------------------------------------------------- native::Resize2dBilinearNHWC

struct Tap {
  int32_t i0, i1;   // neighbours, clamped into the image
  float w;          // weight of i1
};

Tap resizeTap(double offset, double step, int64_t o, int64_t inSize) {
  const double f = offset + step * static_cast<double>(o);
  const double lo = std::floor(f);
  const int64_t k = static_cast<int64_t>(lo);
  const auto clamp = [inSize](int64_t v) { return static_cast<int32_t>(v < 0 ? 0 : v >= inSize ? inSize - 1 : v); };
  return Tap{clamp(k), clamp(k + 1), static_cast<float>(f - lo)};
}

// One output row: r0 / r1 the two source rows, xs the taps along x, c channels; pixels inPix /
// outPix bytes apart, channels contiguous.
void resizeRow(const uint8_t* r0, const uint8_t* r1, int64_t inPix, float wy, const Tap* xs, int64_t width, int64_t c,
               uint8_t* out, int64_t outPix) {
  const float32x4_t vy = vdupq_n_f32(wy);
  for (int64_t x = 0; x < width; ++x) {
    const Tap t = xs[x];
    const float* a = reinterpret_cast<const float*>(r0 + t.i0 * inPix);
    const float* b = reinterpret_cast<const float*>(r0 + t.i1 * inPix);
    const float* cc = reinterpret_cast<const float*>(r1 + t.i0 * inPix);
    const float* d = reinterpret_cast<const float*>(r1 + t.i1 * inPix);
    float* q = reinterpret_cast<float*>(out + x * outPix);
    const float32x4_t vx = vdupq_n_f32(t.w);
    int64_t k = 0;
    for (; k + 4 <= c; k += 4) {
      const float32x4_t va = vld1q_f32(a + k), vc = vld1q_f32(cc + k);
      const float32x4_t top = vaddq_f32(va, vmulq_f32(vsubq_f32(vld1q_f32(b + k), va), vx));
      const float32x4_t bot = vaddq_f32(vc, vmulq_f32(vsubq_f32(vld1q_f32(d + k), vc), vx));
      vst1q_f32(q + k, vaddq_f32(top, vmulq_f32(vsubq_f32(bot, top), vy)));
    }
    for (; k < c; ++k) {
      const float top = a[k] + (b[k] - a[k]) * t.w;
      const float bot = cc[k] + (d[k] - cc[k]) * t.w;
      q[k] = top + (bot - top) * wy;
    }
  }
}

class Resize : public CpuKernel {
 public:
  Resize(const TensorDesc& out, const TensorDesc& in, double oy, double sy, double ox, double sx)
      : out_(out), in_(in), oy_(oy), sy_(sy) {
    xs_.resize((size_t)out.dims[2]);
    for (int64_t x = 0; x < out.dims[2]; ++x) xs_[(size_t)x] = resizeTap(ox, sx, x, in.dims[2]);
  }
  void run(const std::vector<uint8_t*>& p, const Threads& th) override {
    uint8_t* const dst = p[0];
    const uint8_t* const src = p[1];
    const int64_t oh = out_.dims[1], ih = in_.dims[1];
    auto rows = [&](int64_t b, int64_t e) {
      for (int64_t r = b; r < e; ++r) {
        const int64_t n = r / oh, y = r % oh;
        const Tap t = resizeTap(oy_, sy_, y, ih);
        const uint8_t* plane = src + n * in_.strides[0];
        resizeRow(plane + t.i0 * in_.strides[1], plane + t.i1 * in_.strides[1], in_.strides[2], t.w, xs_.data(), out_.dims[2],
                  out_.dims[3], dst + n * out_.strides[0] + y * out_.strides[1], out_.strides[2]);
      }
    };
    parallelFor(th, out_.dims[0] * oh, (uint64_t)(out_.dims[0] * oh * out_.dims[2] * out_.dims[3]) * 4, rows);
  }

 private:
  TensorDesc out_, in_;
  double oy_, sy_;
  std::vector<Tap> xs_;
};

bool coordinatesSane(double offset, double step, int64_t n) {
  const double a = offset, b = offset + step * double(n - 1);
  return std::isfinite(a) && std::isfinite(b) && std::fabs(a) < 1e9 && std::fabs(b) < 1e9;
}

std::unique_ptr<CpuKernel> makeResize(const CpuOperands& o, std::string* why) {
  // (out, in; double[] offset, double[] step, bool pad border, double pad value, double[] ratio, int64_t[] size)
  if (!(*why = shapeOf(o, 2, 6)).empty()) return nullptr;
  const TensorDesc &out = o.tensors[0], &in = o.tensors[1];
  std::vector<double> offset, step, ratio;
  std::vector<int64_t> size;
  bool border = false;
  double pad = 0;
  if (!attrF64s(o.attrs[0], &offset) || !attrF64s(o.attrs[1], &step) || !attrBool(o.attrs[2], &border) ||
      !attrF64(o.attrs[3], &pad) || !attrF64s(o.attrs[4], &ratio) || !attrI64s(o.attrs[5], &size))
    return *why = "attributes are not (double[], double[], bool, double, double[], int64_t[])", nullptr;
  if (out.dtype != DType::F32 || in.dtype != DType::F32 || out.rank != 4 || in.rank != 4)
    return *why = "is not f32 NHWC", nullptr;
  if (out.dims[0] != in.dims[0] || out.dims[3] != in.dims[3]) return *why = "changes the batch or the channels", nullptr;
  if (out.strides[3] != 4 || in.strides[3] != 4) return *why = "has channels that are not contiguous", nullptr;
  if (!border) return *why = "pads with a constant instead of repeating the edge", nullptr;
  if (offset.size() != 2 || step.size() != 2 || size.size() != 2 || ratio.size() != 2)
    return *why = "does not have two offsets, steps, ratios and sizes", nullptr;
  if (ratio[0] != 0 || ratio[1] != 0) return *why = "has a ratio this module does not know the meaning of", nullptr;
  if (size[0] != out.dims[1] || size[1] != out.dims[2]) return *why = "has a size that is not its output's", nullptr;
  if (!coordinatesSane(offset[0], step[0], out.dims[1]) || !coordinatesSane(offset[1], step[1], out.dims[2]))
    return *why = "has source coordinates out of range", nullptr;
  if (!(*why = disjointFrom(o, 0, {1})).empty()) return nullptr;
  // the arrays are (y, x)
  return std::make_unique<Resize>(out, in, offset[0], step[0], offset[1], step[1]);
}

// ---------------------------------------------------------------- native::Greater

class Greater : public CpuKernel {
 public:
  explicit Greater(const Rows<3>& rows) : rows_(rows) {}
  void run(const std::vector<uint8_t*>& p, const Threads& th) override {
    uint8_t* const o = p[0];
    const uint8_t *pa = p[1], *pb = p[2];
    const int64_t so = rows_.innerStride(0), sa = rows_.innerStride(1) / 4, sb = rows_.innerStride(2) / 4;
    auto body = [&](int64_t b, int64_t e) {
      rows_.eachSpan(b, e, [&](const int64_t* off, int64_t n) {
        row(reinterpret_cast<const int32_t*>(pa + off[1]), sa, reinterpret_cast<const int32_t*>(pb + off[2]), sb, o + off[0], so, n);
      });
    };
    parallelFor(th, rows_.count(), (uint64_t)rows_.count() * 9, body);
  }

 private:
  // out[i * so] = a[i * sa] > b[i * sb]; sa, sb in elements (0 broadcasts)
  static void row(const int32_t* a, int64_t sa, const int32_t* b, int64_t sb, uint8_t* out, int64_t so, int64_t n) {
    int64_t i = 0;
    if (so == 1) {
      const uint8x8_t one = vdup_n_u8(1);
      if (sa == 0 && sb == 1) {
        const int32x4_t va = vdupq_n_s32(a[0]);
        for (; i + 8 <= n; i += 8)
          vst1_u8(out + i, vand_u8(vmovn_u16(vcombine_u16(vmovn_u32(vcgtq_s32(va, vld1q_s32(b + i))),
                                                          vmovn_u32(vcgtq_s32(va, vld1q_s32(b + i + 4))))), one));
      } else if (sa == 1 && sb == 0) {
        const int32x4_t vb = vdupq_n_s32(b[0]);
        for (; i + 8 <= n; i += 8)
          vst1_u8(out + i, vand_u8(vmovn_u16(vcombine_u16(vmovn_u32(vcgtq_s32(vld1q_s32(a + i), vb)),
                                                          vmovn_u32(vcgtq_s32(vld1q_s32(a + i + 4), vb)))), one));
      } else if (sa == 1 && sb == 1) {
        for (; i + 8 <= n; i += 8)
          vst1_u8(out + i, vand_u8(vmovn_u16(vcombine_u16(vmovn_u32(vcgtq_s32(vld1q_s32(a + i), vld1q_s32(b + i))),
                                                          vmovn_u32(vcgtq_s32(vld1q_s32(a + i + 4), vld1q_s32(b + i + 4))))),
                                   one));
      }
    }
    for (; i < n; ++i) out[i * so] = a[i * sa] > b[i * sb];
  }
  Rows<3> rows_;
};

std::unique_ptr<CpuKernel> makeGreater(const CpuOperands& o, std::string* why) {
  // (out, a, b)
  if (!(*why = shapeOf(o, 3, 0)).empty()) return nullptr;
  const TensorDesc &out = o.tensors[0], &a = o.tensors[1], &b = o.tensors[2];
  if (out.dtype != DType::Bool || a.dtype != DType::S32 || b.dtype != DType::S32) return *why = "is not s32 > s32 -> bool", nullptr;
  if (a.rank > out.rank || b.rank > out.rank) return *why = "has inputs of a higher rank than its output", nullptr;
  if (!(*why = disjointFrom(o, 0, {1, 2})).empty()) return nullptr;
  // numpy broadcasting: dimensions right-aligned, a size-1 (or absent) dimension repeats
  int64_t sa[kMaxRank] = {}, sb[kMaxRank] = {};
  for (int d = 0; d < out.rank; ++d) {
    const int da = d - (out.rank - a.rank), db = d - (out.rank - b.rank);
    const int64_t na = da >= 0 ? a.dims[da] : 1, nb = db >= 0 ? b.dims[db] : 1;
    if ((na != out.dims[d] && na != 1) || (nb != out.dims[d] && nb != 1)) return *why = "does not broadcast to its output", nullptr;
    sa[d] = na == out.dims[d] && da >= 0 ? a.strides[da] : 0;
    sb[d] = nb == out.dims[d] && db >= 0 ? b.strides[db] : 0;
  }
  Rows<3> rows;
  const int64_t* st[3] = {out.strides, sa, sb};
  if (!rows.init(out.rank, out.dims, st)) return *why = "layout", nullptr;
  if (rows.innerStride(1) % 4 || rows.innerStride(2) % 4) return *why = "has misaligned elements", nullptr;
  return std::make_unique<Greater>(rows);
}

// ---------------------------------------------------------------- native::ScatterND

// 4-byte elements, n of them, so / sd bytes apart
void copy4(uint8_t* o, int64_t so, const uint8_t* s, int64_t sd, int64_t n) {
  if (so == 4 && sd == 4) {
    std::memcpy(o, s, (size_t)n * 4);
    return;
  }
  for (int64_t i = 0; i < n; ++i, o += so, s += sd) std::memcpy(o, s, 4);
}

class ScatterND : public CpuKernel {
 public:
  ScatterND(const TensorDesc& out, const TensorDesc& idx, bool inPlace, const Rows<2>& copy, const Rows<2>& tuples, bool constIdx)
      : out_(out), idx_(idx), inPlace_(inPlace), copy_(copy), tuples_(tuples), constIdx_(constIdx) {}

  void prepare(const std::vector<const uint8_t*>& c) override {
    if (!constIdx_) return;
    if (!targets(c[2], &offs_, &ordered_))
      throw Error("native::ScatterND: a constant index lies outside the tensor it scatters into");
  }

  void run(const std::vector<uint8_t*>& p, const Threads& th) override {
    uint8_t* const dst = p[0];
    std::vector<int64_t> local;
    const std::vector<int64_t>* offs = &offs_;
    bool ordered = ordered_;
    if (!constIdx_) {
      if (!targets(p[2], &local, &ordered))
        throw Error("native::ScatterND: an index lies outside the tensor it scatters into (the vendor's kernel would write out of bounds)");
      offs = &local;
    }
    if (!inPlace_) {
      const uint8_t* src = p[1];
      auto body = [&](int64_t b, int64_t e) {
        copy_.eachSpan(b, e, [&](const int64_t* off, int64_t n) {
          copy4(dst + off[0], copy_.innerStride(0), src + off[1], copy_.innerStride(1), n);
        });
      };
      parallelFor(th, copy_.count(), (uint64_t)copy_.count() * 8, body);
    }
    const uint8_t* upd = p[3];
    const int64_t* o = offs->data();
    auto second = [&](int64_t b, int64_t e) {
      int64_t k = b;
      tuples_.eachSpan(b, e, [&](const int64_t* off, int64_t n) {
        const uint8_t* u = upd + off[1];
        for (int64_t i = 0; i < n; ++i, ++k, u += tuples_.innerStride(1)) std::memcpy(dst + o[k], u, 4);
      });
    };
    // No two updates land on one element when the targets only ever increase; otherwise the
    // order decides which one stays (the last, as in the vendor's kernel).
    if (ordered) parallelFor(th, tuples_.count(), (uint64_t)tuples_.count() * 16, second);
    else second(0, tuples_.count());
  }

 private:
  // The byte offset in the output of every update, in order; false when an index is out of
  // range. A negative index counts from the end of its dimension, as in the vendor's kernel.
  bool targets(const uint8_t* idx, std::vector<int64_t>* offs, bool* ordered) const {
    const int r = out_.rank;
    const int64_t comp = idx_.strides[idx_.rank - 1];
    offs->resize((size_t)tuples_.count());
    int64_t k = 0, prev = -1;
    bool ok = true, inc = true;
    tuples_.eachSpan(0, tuples_.count(), [&](const int64_t* off, int64_t n) {
      const uint8_t* t = idx + off[0];
      for (int64_t i = 0; i < n; ++i, ++k, t += tuples_.innerStride(0)) {
        int64_t o = 0;
        for (int d = 0; d < r; ++d) {
          int64_t v;
          std::memcpy(&v, t + d * comp, 8);
          if (v < 0) v += out_.dims[d];
          if (v < 0 || v >= out_.dims[d]) ok = false;
          o += v * out_.strides[d];
        }
        (*offs)[(size_t)k] = o;
        inc = inc && o > prev;
        prev = o;
      }
    });
    *ordered = inc;
    return ok;
  }
  TensorDesc out_, idx_;
  bool inPlace_;
  Rows<2> copy_;     // (out, data)
  Rows<2> tuples_;   // (index tuples, updates) over the index tensor's outer dimensions
  bool constIdx_;
  std::vector<int64_t> offs_;
  bool ordered_ = false;
};

std::unique_ptr<CpuKernel> makeScatterND(const CpuOperands& o, std::string* why) {
  // (out, data, indices, updates; Str reduction)
  if (!(*why = shapeOf(o, 4, 1)).empty()) return nullptr;
  const TensorDesc &out = o.tensors[0], &data = o.tensors[1], &idx = o.tensors[2], &upd = o.tensors[3];
  std::string reduction;
  if (!attrStr(o.attrs[0], &reduction)) return *why = "attribute is not a string", nullptr;
  if (reduction != "none") return *why = "reduces with '" + reduction + "'", nullptr;
  if (out.dtype != DType::F32 || data.dtype != DType::F32 || upd.dtype != DType::F32 || idx.dtype != DType::S64)
    return *why = "is not f32 data with s64 indices", nullptr;
  const int r = data.rank, q = idx.rank;
  if (r < 1 || q < 1 || idx.dims[q - 1] != r) return *why = "does not index single elements", nullptr;
  if (upd.rank != q - 1) return *why = "has updates of another shape than its indices", nullptr;
  for (int d = 0; d + 1 < q; ++d)
    if (upd.dims[d] != idx.dims[d]) return *why = "has updates of another shape than its indices", nullptr;
  if (!sameDims(out, data)) return *why = "changes the shape", nullptr;
  if (!(*why = disjointFrom(o, 0, {2, 3})).empty()) return nullptr;
  const bool inPlace = o.same[0][1];
  if (!inPlace && o.overlap[0][1]) return *why = "writes over its data partly", nullptr;
  Rows<2> copy, tuples;
  const int64_t* cs[2] = {out.strides, data.strides};
  const int64_t* ts[2] = {idx.strides, upd.strides};
  if (!copy.init(r, out.dims, cs)) return *why = "layout", nullptr;
  if (q == 1) {   // a single index tuple
    const int64_t one = 1, zero[2] = {0, 0};
    const int64_t* z[2] = {zero, zero + 1};
    if (!tuples.init(1, &one, z)) return *why = "layout", nullptr;
  } else if (!tuples.init(q - 1, idx.dims, ts)) {
    return *why = "layout", nullptr;
  }
  return std::make_unique<ScatterND>(out, idx, inPlace, copy, tuples, idx.constant);
}

// ---------------------------------------------------------------- native::GatherND

class GatherND : public CpuKernel {
 public:
  GatherND(const TensorDesc& out, const TensorDesc& data, const TensorDesc& idx, const Rows<1>& tuples, const Rows<2>& slice, int k)
      : data_(data), idx_(idx), tuples_(tuples), slice_(slice), k_(k) {
    // the output's leading dimensions walk like the index tuples
    for (int d = 0; d + 1 < idx.rank; ++d) {
      outDims_.push_back(out.dims[d]);
      outStrides_.push_back(out.strides[d]);
    }
  }
  void run(const std::vector<uint8_t*>& p, const Threads& th) override {
    uint8_t* const out = p[0];
    const uint8_t *table = p[1], *idx = p[2];
    const size_t e = dtypeSize(data_.dtype);
    const int64_t comp = idx_.strides[idx_.rank - 1];
    // Every index first: one out of range and nothing is written.
    std::vector<int64_t>& src = src_;
    src.resize((size_t)tuples_.count());
    int64_t k = 0;
    bool ok = true;
    tuples_.eachSpan(0, tuples_.count(), [&](const int64_t* off, int64_t n) {
      const uint8_t* t = idx + off[0];
      for (int64_t i = 0; i < n; ++i, ++k, t += tuples_.innerStride(0)) {
        int64_t o = 0;
        for (int d = 0; d < k_; ++d) {
          int64_t v;
          if (idx_.dtype == DType::S64) {
            std::memcpy(&v, t + d * comp, 8);
          } else {
            int32_t w;
            std::memcpy(&w, t + d * comp, 4);
            v = w;
          }
          if (v < 0 || v >= data_.dims[d]) ok = false;
          o += v * data_.strides[d];
        }
        src[(size_t)k] = o;
      }
    });
    if (!ok) throw Error("native::GatherND: an index lies outside the table (the vendor's kernel would read out of bounds)");
    const bool rowCopy = slice_.rows() == 1 && slice_.innerStride(0) == (int64_t)e && slice_.innerStride(1) == (int64_t)e;
    auto body = [&](int64_t b, int64_t en) {
      for (int64_t t = b; t < en; ++t) {
        uint8_t* o = out + outOffset(t);
        const uint8_t* s = table + src[(size_t)t];
        if (rowCopy) {
          std::memcpy(o, s, (size_t)slice_.inner() * e);
          continue;
        }
        slice_.eachSpan(0, slice_.count(), [&](const int64_t* off, int64_t n) {
          for (int64_t i = 0; i < n; ++i) std::memcpy(o + off[0] + i * slice_.innerStride(0), s + off[1] + i * slice_.innerStride(1), e);
        });
      }
    };
    parallelFor(th, tuples_.count(), (uint64_t)(tuples_.count() * slice_.count()) * e * 2, body);
  }

 private:
  // Output byte offset of tuple t.
  int64_t outOffset(int64_t t) const {
    int64_t o = 0;
    for (int d = (int)outDims_.size() - 1; d >= 0; --d) {
      o += (t % outDims_[d]) * outStrides_[d];
      t /= outDims_[d];
    }
    return o;
  }

  TensorDesc data_, idx_;
  Rows<1> tuples_;   // over the index tensor's leading dimensions
  Rows<2> slice_;    // (out, data) over what one tuple picks
  int k_;
  std::vector<int64_t> outDims_, outStrides_;
  std::vector<int64_t> src_;
};

std::unique_ptr<CpuKernel> makeGatherND(const CpuOperands& o, std::string* why) {
  // (out, data, indices; int64_t batch dims)
  if (!(*why = shapeOf(o, 3, 1)).empty()) return nullptr;
  const TensorDesc &out = o.tensors[0], &data = o.tensors[1], &idx = o.tensors[2];
  int64_t batch = -1;
  if (!attrI64(o.attrs[0], &batch)) return *why = "attribute is not an int64_t", nullptr;
  if (batch != 0) return *why = "has batch dimensions", nullptr;
  if (idx.dtype != DType::S32 && idx.dtype != DType::S64) return *why = "has indices that are not s32 or s64", nullptr;
  if (out.dtype != data.dtype) return *why = "changes the element type", nullptr;
  const int r = data.rank, q = idx.rank;
  if (q < 1 || idx.dims[q - 1] < 1 || idx.dims[q - 1] > r) return *why = "has index tuples longer than its data's rank", nullptr;
  const int k = (int)idx.dims[q - 1];
  if (out.rank != (q - 1) + (r - k)) return *why = "has an output of another shape", nullptr;
  for (int d = 0; d + 1 < q; ++d)
    if (out.dims[d] != idx.dims[d]) return *why = "has an output of another shape", nullptr;
  for (int d = k; d < r; ++d)
    if (out.dims[q - 1 + d - k] != data.dims[d]) return *why = "has an output of another shape", nullptr;
  if (!(*why = disjointFrom(o, 0, {1, 2})).empty()) return nullptr;
  Rows<1> tuples;
  Rows<2> slice;
  const int64_t one = 1, zero = 0;
  const int64_t* z[1] = {&zero};
  const int64_t* ts[1] = {idx.strides};
  if (q == 1 ? !tuples.init(1, &one, z) : !tuples.init(q - 1, idx.dims, ts)) return *why = "layout", nullptr;
  if (r == k) {
    const int64_t* z2[2] = {&zero, &zero};
    if (!slice.init(1, &one, z2)) return *why = "layout", nullptr;
  } else {
    const int64_t* ss[2] = {out.strides + (q - 1), data.strides + k};
    if (!slice.init(r - k, data.dims + k, ss)) return *why = "layout", nullptr;
  }
  return std::make_unique<GatherND>(out, data, idx, tuples, slice, k);
}

// ---------------------------------------------------------------- native::View

// A view whose output does not lie on its input. The vendor's kernel writes nothing then: to
// it a view only re-describes bytes. No model has shown what the vendor's runtime does around
// such a node (none has one), so it is refused rather than copied.
std::unique_ptr<CpuKernel> makeView(const CpuOperands& o, std::string* why) {
  (void)o;
  *why = "has its output elsewhere than its input; the vendor's kernel moves no data, and what its runtime does "
         "with such a view was never observed";
  return nullptr;
}

}  // namespace

bool cpuKernelKnown(const std::string& op) {
  return op == "quant::quantize" || op == "quant::dequantize" || op == "native::Cast" || op == "native::ReduceSum" ||
         op == "native::Softmax" || op == "native::Resize2dBilinearNHWC" || op == "native::Greater" ||
         op == "native::ScatterND" || op == "native::GatherND" || op == "native::View";
}

std::unique_ptr<CpuKernel> makeCpuKernel(const std::string& op, const CpuOperands& o, std::string* why) {
  why->clear();
  if (o.overlap.size() != o.tensors.size() || o.same.size() != o.tensors.size()) {
    *why = "operand overlap not given";
    return nullptr;
  }
  if (op == "quant::quantize") return makeQuantize(o, why);
  if (op == "quant::dequantize") return makeDequantize(o, why);
  if (op == "native::Cast") return makeCast(o, why);
  if (op == "native::ReduceSum") return makeReduceSum(o, why);
  if (op == "native::Softmax") return makeSoftmax(o, why);
  if (op == "native::Resize2dBilinearNHWC") return makeResize(o, why);
  if (op == "native::Greater") return makeGreater(o, why);
  if (op == "native::ScatterND") return makeScatterND(o, why);
  if (op == "native::GatherND") return makeGatherND(o, why);
  if (op == "native::View") return makeView(o, why);
  *why = "has no kernel here";
  return nullptr;
}

}  // namespace detail
}  // namespace bpurt
