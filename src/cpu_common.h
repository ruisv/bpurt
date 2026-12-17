// Helpers the CPU kernels share (cpu_kernels.cc, cpu_nn.cc): walking strided tensors, splitting
// work across threads, reading attributes, the checks every kernel makes first.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "cpu/worker_pool.h"
#include "cpu_kernels.h"

namespace bpurt {
namespace detail {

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
  // The offsets of element i (in index order).
  void at(int64_t i, int64_t* off) const {
    const int64_t n = inner();
    offsets(i / n, off);
    for (int t = 0; t < N; ++t) off[t] += (i % n) * st_[t][rank_ - 1];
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
inline constexpr uint64_t kParallelBytes = 1 << 20;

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

inline bool sameDims(const TensorDesc& a, const TensorDesc& b) {
  if (a.rank != b.rank) return false;
  for (int d = 0; d < a.rank; ++d)
    if (a.dims[d] != b.dims[d]) return false;
  return true;
}

inline bool attrArray(const Attr& a, DType t, size_t* n) {
  const size_t e = dtypeSize(t);
  if (a.kind != Attr::kArray || a.dtype != t || a.bytes.size() % e) return false;
  *n = a.bytes.size() / e;
  return true;
}
inline bool attrF64s(const Attr& a, std::vector<double>* v) {
  size_t n = 0;
  if (!attrArray(a, DType::F64, &n)) return false;
  v->resize(n);
  if (n) std::memcpy(v->data(), a.bytes.data(), n * 8);
  return true;
}
inline bool attrI64s(const Attr& a, std::vector<int64_t>* v) {
  size_t n = 0;
  if (!attrArray(a, DType::S64, &n)) return false;
  v->resize(n);
  if (n) std::memcpy(v->data(), a.bytes.data(), n * 8);
  return true;
}
inline bool attrBool(const Attr& a, bool* v) {
  if (a.kind != Attr::kScalar || a.dtype != DType::Bool || a.bytes.size() != 1 || a.bytes[0] > 1) return false;
  *v = a.bytes[0] != 0;
  return true;
}
inline bool attrI64(const Attr& a, int64_t* v) {
  if (a.kind != Attr::kScalar || a.dtype != DType::S64 || a.bytes.size() != 8) return false;
  std::memcpy(v, a.bytes.data(), 8);
  return true;
}
inline bool attrF64(const Attr& a, double* v) {
  if (a.kind != Attr::kScalar || a.dtype != DType::F64 || a.bytes.size() != 8) return false;
  std::memcpy(v, a.bytes.data(), 8);
  return true;
}
inline bool attrF32(const Attr& a, float* v) {
  if (a.kind != Attr::kScalar || a.dtype != DType::F32 || a.bytes.size() != 4) return false;
  std::memcpy(v, a.bytes.data(), 4);
  return true;
}
inline bool attrStr(const Attr& a, std::string* v) {
  if (a.kind != Attr::kString) return false;
  v->assign(a.bytes.begin(), a.bytes.end());
  return true;
}

// The checks every kernel makes first: how many tensors and attributes, and that no tensor is
// empty or has a negative stride (the kernels walk forward through memory).
inline std::string shapeOf(const CpuOperands& o, size_t tensors, size_t attrs) {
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
inline std::string disjointFrom(const CpuOperands& o, size_t out, std::initializer_list<size_t> ins) {
  for (size_t i : ins)
    if (o.overlap[out][i]) return "writes over one of its inputs";
  return {};
}

}  // namespace detail
}  // namespace bpurt
