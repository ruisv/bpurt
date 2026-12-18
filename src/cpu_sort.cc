// native::Sort — the vendor's CPU Sort, bit for bit (the formula is in cpu_kernels.h).
//
// The vendor's kernel (a reference one; there is no vectorised one) takes each row along the
// sorted axis, makes a pair (value, index) of every element — the index narrowed to the type
// of the index output — and sorts the pairs with libstdc++'s std::sort, or std::stable_sort
// when `stable` is set, under
//
//   ascending:   a before b  <=>  a.v < b.v || (a.v == b.v && a.i < b.i)
//   descending:  a before b  <=>  a.v > b.v || (a.v == b.v && a.i < b.i)
//
// (f16 compared as float, integers as signed numbers), then writes the pairs' values and
// indices out in that order. Ties therefore come out in index order in both directions and
// with either algorithm, -0.0 and 0.0 are a tie, and the values written are the input's own
// bits. Found by calling the vendor's kernel on 5040 rows with NaNs (none to all), ties, +-0
// and inf, of 1 to 4097 elements: every row equals std::sort / std::stable_sort under the
// comparison above, and each other candidate differs on over a thousand rows (std::pair's
// operator<, the value alone, descending as ascending reversed, NaN as the largest value,
// the two algorithms swapped).
//
// A NaN compares false with everything, so a row holding one is not ordered by that
// comparison, and where the NaNs and their neighbours end up depends on every step of the
// algorithm. Those rows — and rows whose narrowed indices repeat, and s64 rows — are sorted
// here by the same two algorithms, comparison for comparison:
//   * introsort: the median of the second, middle and last elements moved to the front as
//     the pivot, partitions until 16 elements are left, a heap sort for a part still longer
//     after 2 log2(n) levels, then one insertion sort over the row;
//   * merge sort with a buffer of (n + 1) / 2 pairs: each half insertion-sorted in runs of 7
//     and merged pairwise, back and forth through the buffer, then the halves merged —
//     forward when they are the same length, backward otherwise.
// Where libstdc++ scans without a bound (the partition, the final insertion sort), the scan
// here stops at the row's ends: past them the vendor's kernel would read outside its buffer,
// and run() throws instead. Every other row has one sorted order only, found here by sorting
// 64-bit keys (value, index): with a radix sort, or std::sort for rows under 48 elements.
//
// The vendor's kernel also takes other axes than the last (it transposes) and strided rows;
// the compiler hands it the last axis, transposing around the node itself.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <type_traits>

#include "cpu_common.h"

namespace bpurt {
namespace detail {

namespace {

// ---------------------------------------------------------------- element types

// How the vendor's comparison sees a stored element (`S`, kept as its bits), and the 32-bit
// key that orders the elements of a row without NaNs the same way, ties equal.
struct I8 {
  using S = int8_t;
  static int32_t value(S v) { return v; }
  static bool nan(S) { return false; }
  static uint32_t key(S v) { return (uint32_t)(int32_t)v ^ 0x80000000u; }
};
struct I16 {
  using S = int16_t;
  static int32_t value(S v) { return v; }
  static bool nan(S) { return false; }
  static uint32_t key(S v) { return (uint32_t)(int32_t)v ^ 0x80000000u; }
};
struct I32 {
  using S = int32_t;
  static int32_t value(S v) { return v; }
  static bool nan(S) { return false; }
  static uint32_t key(S v) { return (uint32_t)v ^ 0x80000000u; }
};
struct I64 {   // no 32-bit key: always sorted by the vendor's algorithms
  using S = int64_t;
  static int64_t value(S v) { return v; }
  static bool nan(S) { return false; }
  static uint32_t key(S) { return 0; }
};
inline uint32_t floatKey(float f) {
  if (f == 0.0f) f = 0.0f;   // -0.0 ties with 0.0
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
struct F32 {
  using S = uint32_t;
  static float value(S v) {
    float f;
    std::memcpy(&f, &v, 4);
    return f;
  }
  static bool nan(S v) { return std::isnan(value(v)); }
  static uint32_t key(S v) { return floatKey(value(v)); }
};
struct F16 {
  using S = uint16_t;
  static float value(S v) {   // exact
    __fp16 h;
    std::memcpy(&h, &v, 2);
    return (float)h;
  }
  static bool nan(S v) { return std::isnan(value(v)); }
  static uint32_t key(S v) { return floatKey(value(v)); }
};

template <class S, class I>
struct Pair {
  S v;
  I i;
};

// The vendor's comparison.
template <class E, class I, bool Desc>
struct Before {
  bool operator()(const Pair<typename E::S, I>& a, const Pair<typename E::S, I>& b) const {
    const auto x = E::value(a.v), y = E::value(b.v);
    if (Desc ? x > y : x < y) return true;
    return x == y && a.i < b.i;
  }
};

// A scan the vendor's code makes without a bound would leave the row.
struct OutOfRow {};

// ---------------------------------------------------------------- libstdc++'s std::sort

template <class P, class L>
class Introsort {
 public:
  Introsort(P* a, int64_t n, L before) : a_(a), n_(n), before_(before) {}
  void sort() {
    if (n_ == 0) return;
    loop(0, n_, 2 * (63 - __builtin_clzll((unsigned long long)n_)));
    if (n_ > 16) {
      insertion(0, 16);
      for (int64_t i = 16; i < n_; ++i) linearInsert(i);
    } else {
      insertion(0, n_);
    }
  }

 private:
  bool lt(int64_t x, int64_t y) const { return before_(a_[x], a_[y]); }
  void swap(int64_t x, int64_t y) { std::swap(a_[x], a_[y]); }

  void loop(int64_t first, int64_t last, int64_t depth) {
    while (last - first > 16) {
      if (depth == 0) {
        heapSort(first, last);
        return;
      }
      --depth;
      const int64_t cut = partitionPivot(first, last);
      loop(cut, last, depth);
      last = cut;
    }
  }
  int64_t partitionPivot(int64_t first, int64_t last) {
    const int64_t a = first + 1, b = first + (last - first) / 2, c = last - 1;
    if (lt(a, b)) {
      if (lt(b, c)) swap(first, b);
      else if (lt(a, c)) swap(first, c);
      else swap(first, a);
    } else if (lt(a, c)) {
      swap(first, a);
    } else if (lt(b, c)) {
      swap(first, c);
    } else {
      swap(first, b);
    }
    // the pivot stays at `first`
    int64_t f = first + 1, l = last;
    while (true) {
      while (lt(f, first))
        if (++f >= n_) throw OutOfRow();
      --l;
      while (lt(first, l))
        if (--l < 0) throw OutOfRow();
      if (!(f < l)) return f;
      swap(f, l);
      ++f;
    }
  }
  // std::__partial_sort(first, last, last): a heap, then popped from the back.
  void heapSort(int64_t first, int64_t last) {
    P* b = a_ + first;
    const int64_t len = last - first;
    if (len >= 2)
      for (int64_t parent = (len - 2) / 2;; --parent) {
        adjustHeap(b, parent, len, b[parent]);
        if (parent == 0) break;
      }
    for (int64_t end = len; end > 1;) {
      --end;
      const P v = b[end];
      b[end] = b[0];
      adjustHeap(b, 0, end, v);
    }
  }
  void adjustHeap(P* b, int64_t hole, int64_t len, P v) {
    const int64_t top = hole;
    int64_t second = hole;
    while (second < (len - 1) / 2) {
      second = 2 * (second + 1);
      if (before_(b[second], b[second - 1])) --second;
      b[hole] = b[second];
      hole = second;
    }
    if ((len & 1) == 0 && second == (len - 2) / 2) {
      second = 2 * (second + 1);
      b[hole] = b[second - 1];
      hole = second - 1;
    }
    int64_t parent = (hole - 1) / 2;
    while (hole > top && before_(b[parent], v)) {
      b[hole] = b[parent];
      hole = parent;
      parent = (hole - 1) / 2;
    }
    b[hole] = v;
  }
  void insertion(int64_t first, int64_t last) {
    if (first == last) return;
    for (int64_t i = first + 1; i < last; ++i) {
      if (lt(i, first)) {
        const P v = a_[i];
        std::memmove(a_ + first + 1, a_ + first, size_t(i - first) * sizeof(P));
        a_[first] = v;
      } else {
        linearInsert(i);
      }
    }
  }
  void linearInsert(int64_t last) {
    const P v = a_[last];
    int64_t next = last - 1;
    while (true) {
      if (next < 0) throw OutOfRow();
      if (!before_(v, a_[next])) break;
      a_[last] = a_[next];
      last = next--;
    }
    a_[last] = v;
  }

  P* a_;
  int64_t n_;
  L before_;
};

// ---------------------------------------------------------------- libstdc++'s std::stable_sort

template <class P, class L>
class MergeSort {
 public:
  // `buf` holds (n + 1) / 2 pairs.
  MergeSort(P* a, int64_t n, P* buf, L before) : a_(a), n_(n), buf_(buf), before_(before) {}
  void sort() {
    if (n_ == 0) return;
    // std::__stable_sort_adaptive with a buffer of half the row, as the vendor's allocation
    // gets it: the halves are each sorted through the buffer, then merged.
    const int64_t len1 = (n_ + 1) / 2, len2 = n_ - len1;
    P* const mid = a_ + len1;
    withBuffer(a_, mid);
    withBuffer(mid, a_ + n_);
    if (len1 <= len2) {
      P* const e = std::copy(a_, mid, buf_);
      P *f1 = buf_, *f2 = mid, *out = a_;
      const P* l2 = a_ + n_;
      while (f1 != e && f2 != l2) *out++ = before_(*f2, *f1) ? *f2++ : *f1++;
      std::copy(f1, e, out);
    } else {
      P* const e = std::copy(mid, a_ + n_, buf_);
      backward(a_, mid, buf_, e, a_ + n_);
    }
  }

 private:
  void withBuffer(P* first, P* last) {
    const int64_t len = last - first;
    int64_t step = 7;
    P* f = first;
    for (; last - f >= step; f += step) insertion(f, f + step);
    insertion(f, last);
    while (step < len) {
      loop(first, last, buf_, step);
      step *= 2;
      loop(buf_, buf_ + len, first, step);
      step *= 2;
    }
  }
  void loop(P* first, P* last, P* out, int64_t step) {
    const int64_t two = 2 * step;
    while (last - first >= two) {
      out = merge(first, first + step, first + step, first + two, out);
      first += two;
    }
    step = std::min<int64_t>(last - first, step);
    merge(first, first + step, first + step, last, out);
  }
  P* merge(P* f1, P* l1, P* f2, P* l2, P* out) {
    while (f1 != l1 && f2 != l2) *out++ = before_(*f2, *f1) ? *f2++ : *f1++;
    out = std::copy(f1, l1, out);
    return std::copy(f2, l2, out);
  }
  void backward(P* first1, P* last1, P* first2, P* last2, P* out) {
    if (first1 == last1) {
      std::copy_backward(first2, last2, out);
      return;
    }
    if (first2 == last2) return;
    --last1;
    --last2;
    while (true) {
      if (before_(*last2, *last1)) {
        *--out = *last1;
        if (first1 == last1) {
          std::copy_backward(first2, ++last2, out);
          return;
        }
        --last1;
      } else {
        *--out = *last2;
        if (first2 == last2) return;
        --last2;
      }
    }
  }
  // As in std::sort. The inner scan stops at *first at the latest: v was found not to come
  // before it, and the scan does not move it.
  void insertion(P* first, P* last) {
    if (first == last) return;
    for (P* i = first + 1; i < last; ++i) {
      const P v = *i;
      if (before_(v, *first)) {
        std::memmove(first + 1, first, size_t(i - first) * sizeof(P));
        *first = v;
        continue;
      }
      P* hole = i;
      for (P* next = i - 1; before_(v, *next); --next) {
        *hole = *next;
        hole = next;
      }
      *hole = v;
    }
  }

  P* a_;
  int64_t n_;
  P* buf_;
  L before_;
};

// ---------------------------------------------------------------- rows without NaNs

// Keys (key << 32 | position) in position order, sorted by key with ties kept in position
// order: a least-significant-digit radix sort over the key's four bytes, each pass stable,
// passes where every key has the same byte skipped. `tmp` holds n keys. std::sort loses most
// of its time to mispredicted branches: on a different row of random keys each time, the two
// are even at 48 elements, and the radix sort is 2.9x as fast at 256 and 5.4x at 5000. (On
// one row sorted over and over, the branch predictor learns it, and std::sort looks faster
// than it is up to some 500 elements.)
void radixSort(uint64_t* a, uint64_t* tmp, int64_t n) {
  uint32_t count[4][256];
  std::memset(count, 0, sizeof count);
  for (int64_t k = 0; k < n; ++k) {
    const uint32_t v = uint32_t(a[k] >> 32);
    ++count[0][v & 255], ++count[1][(v >> 8) & 255], ++count[2][(v >> 16) & 255], ++count[3][v >> 24];
  }
  uint64_t *src = a, *dst = tmp;
  for (int d = 0; d < 4; ++d) {
    const int shift = 32 + 8 * d;
    if (count[d][(src[0] >> shift) & 255] == uint32_t(n)) continue;
    uint32_t at[256], sum = 0;
    for (int b = 0; b < 256; ++b) at[b] = sum, sum += count[d][b];
    for (int64_t k = 0; k < n; ++k) dst[at[(src[k] >> shift) & 255]++] = src[k];
    std::swap(src, dst);
  }
  if (src != a) std::memcpy(a, src, size_t(n) * sizeof(uint64_t));
}

// ---------------------------------------------------------------- the kernel

template <class T>
inline T loadAt(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof v);
  return v;
}
template <class T>
inline void storeAt(uint8_t* p, T v) {
  std::memcpy(p, &v, sizeof v);
}

// Rows along the axis of (values, indices, input), `n` elements each, `step[]` bytes apart.
template <class E, class I>
class Sort : public CpuKernel {
  using S = typename E::S;
  using P = Pair<S, I>;

 public:
  Sort(const Rows<3>& rows, int64_t n, const int64_t* step, bool desc, bool stable)
      : rows_(rows), n_(n), desc_(desc), stable_(stable) {
    for (int t = 0; t < 3; ++t) step_[t] = step[t];
    // Narrowed indices stay distinct and in order up to the type's largest value.
    const bool narrowed = sizeof(I) < 8 && n > (int64_t(1) << (8 * sizeof(I) - 1));
    alwaysExact_ = std::is_same<E, I64>::value || narrowed;
    // pairs, or keys and the radix sort's second array; then the merge sort's buffer
    keyBytes_ = alignUp(size_t(n) * std::max(sizeof(P), 2 * sizeof(uint64_t)));
    perRow_ = keyBytes_ + (stable ? alignUp(size_t((n + 1) / 2) * sizeof(P)) : 0);
  }

  void run(const std::vector<uint8_t*>& p, const Threads& th) override {
    uint8_t* const vo = p[0];
    uint8_t* const io = p[1];
    const uint8_t* const x = p[2];
    const int64_t rows = rows_.count();
    const uint64_t bytes = uint64_t(rows) * uint64_t(n_) * 24;
    const bool split = th.pool && th.count > 1 && rows > 1 && bytes >= kParallelBytes;
    // Scratch for one row per piece of work: parallelFor hands out at most min(rows,
    // 4 x threads) pieces (cpu_common.h), each taking the next slot.
    const int64_t slots = split ? std::min<int64_t>(rows, int64_t(th.count) * 4) : 1;
    scratch_.resize(size_t(slots) * perRow_ / sizeof(uint64_t) + 1);
    std::atomic<int64_t> nextSlot{0};
    std::atomic<bool> outOfRow{false}, outOfSlots{false};
    auto body = [&](int64_t b, int64_t e) {
      const int64_t slot = nextSlot.fetch_add(1);
      if (slot >= slots) {
        outOfSlots = true;
        return;
      }
      uint8_t* const s = reinterpret_cast<uint8_t*>(scratch_.data()) + size_t(slot) * perRow_;
      rows_.eachSpan(b, e, [&](const int64_t* off, int64_t m) {
        for (int64_t r = 0; r < m; ++r) {
          try {
            row(vo + off[0] + r * rows_.innerStride(0), io + off[1] + r * rows_.innerStride(1),
                x + off[2] + r * rows_.innerStride(2), s);
          } catch (const OutOfRow&) {
            outOfRow = true;
          }
        }
      });
    };
    if (split) parallelFor(th, rows, bytes, body);
    else body(0, rows);
    if (outOfSlots) throw Error("native::Sort: the work was split into more pieces than it has scratch for");
    if (outOfRow)
      throw Error("native::Sort: a row with NaNs leads the vendor's sorting outside the row (its kernel would read out of "
                  "bounds there)");
  }

 private:
  static size_t alignUp(size_t v) { return (v + 15) & ~size_t(15); }

  void row(uint8_t* vo, uint8_t* io, const uint8_t* x, uint8_t* scratch) const {
    const int64_t n = n_, sv = step_[0], si = step_[1], sx = step_[2];
    if (!alwaysExact_) {
      uint64_t* keys = reinterpret_cast<uint64_t*>(scratch);
      bool nan = false;
      for (int64_t k = 0; k < n && !nan; ++k) {
        const S v = loadAt<S>(x + k * sx);
        nan = E::nan(v);
        const uint32_t key = desc_ ? ~E::key(v) : E::key(v);
        keys[k] = uint64_t(key) << 32 | uint64_t(k);
      }
      if (!nan) {
        if (n >= 48) radixSort(keys, keys + n, n);
        else std::sort(keys, keys + n);
        for (int64_t k = 0; k < n; ++k) {
          const int64_t i = int64_t(uint32_t(keys[k]));
          std::memcpy(vo + k * sv, x + i * sx, sizeof(S));
          storeAt<I>(io + k * si, I(i));
        }
        return;
      }
    }
    P* pairs = reinterpret_cast<P*>(scratch);
    for (int64_t k = 0; k < n; ++k) pairs[k] = P{loadAt<S>(x + k * sx), I(int32_t(k))};
    if (desc_) order<true>(pairs, scratch);
    else order<false>(pairs, scratch);
    for (int64_t k = 0; k < n; ++k) {
      storeAt<S>(vo + k * sv, pairs[k].v);
      storeAt<I>(io + k * si, pairs[k].i);
    }
  }
  template <bool Desc>
  void order(P* pairs, uint8_t* scratch) const {
    const Before<E, I, Desc> before;
    if (stable_) {
      P* buf = reinterpret_cast<P*>(scratch + keyBytes_);
      MergeSort<P, Before<E, I, Desc>>(pairs, n_, buf, before).sort();
    } else {
      Introsort<P, Before<E, I, Desc>>(pairs, n_, before).sort();
    }
  }

  Rows<3> rows_;
  int64_t n_;
  int64_t step_[3];
  bool desc_, stable_, alwaysExact_ = false;
  size_t keyBytes_ = 0, perRow_ = 0;
  std::vector<uint64_t> scratch_;
};

template <class E>
std::unique_ptr<CpuKernel> sortOf(DType index, const Rows<3>& rows, int64_t n, const int64_t* step, bool desc, bool stable) {
  switch (index) {
    case DType::S8: return std::make_unique<Sort<E, int8_t>>(rows, n, step, desc, stable);
    case DType::S16: return std::make_unique<Sort<E, int16_t>>(rows, n, step, desc, stable);
    case DType::S32: return std::make_unique<Sort<E, int32_t>>(rows, n, step, desc, stable);
    default: return std::make_unique<Sort<E, int64_t>>(rows, n, step, desc, stable);
  }
}

}  // namespace

std::unique_ptr<CpuKernel> makeSort(const CpuOperands& o, std::string* why) {
  // (values, indices, in; int64_t dim, bool descending, bool stable)
  if (!(*why = shapeOf(o, 3, 3)).empty()) return nullptr;
  const TensorDesc &vals = o.tensors[0], &idx = o.tensors[1], &in = o.tensors[2];
  int64_t dim = 0;
  bool desc = false, stable = false;
  if (!attrI64(o.attrs[0], &dim) || !attrBool(o.attrs[1], &desc) || !attrBool(o.attrs[2], &stable))
    return *why = "attributes are not (int64_t, bool, bool)", nullptr;
  const DType t = in.dtype;
  if (t != DType::F32 && t != DType::F16 && t != DType::S8 && t != DType::S16 && t != DType::S32 && t != DType::S64)
    return *why = std::string("sorts ") + dtypeName(t) + ", not f32, f16, s8, s16, s32 or s64", nullptr;
  if (vals.dtype != t) return *why = "changes the element type", nullptr;
  if (idx.dtype != DType::S8 && idx.dtype != DType::S16 && idx.dtype != DType::S32 && idx.dtype != DType::S64)
    return *why = std::string("has indices of type ") + dtypeName(idx.dtype) + ", not s8, s16, s32 or s64", nullptr;
  if (!sameDims(vals, in) || !sameDims(idx, in)) return *why = "has outputs of another shape than its input", nullptr;
  const int r = in.rank;
  if (r < 1 || dim < -r || dim >= r) return *why = "has its axis out of range", nullptr;
  if (dim < 0) dim += r;
  const int64_t n = in.dims[dim];
  if (n > INT32_MAX) return *why = "sorts rows of 2^31 elements or more (the vendor counts them in an int)", nullptr;
  if (!(*why = disjointFrom(o, 0, {1, 2})).empty() || !(*why = disjointFrom(o, 1, {2})).empty()) return nullptr;
  TensorDesc sv = vals, si = idx, sx = in;   // the axis taken out: one element per row
  sv.dims[dim] = si.dims[dim] = sx.dims[dim] = 1;
  Rows<3> rows;
  const int64_t* st[3] = {sv.strides, si.strides, sx.strides};
  if (!rows.init(r, sx.dims, st)) return *why = "layout", nullptr;
  const int64_t step[3] = {vals.strides[dim], idx.strides[dim], in.strides[dim]};
  switch (t) {
    case DType::F32: return sortOf<F32>(idx.dtype, rows, n, step, desc, stable);
    case DType::F16: return sortOf<F16>(idx.dtype, rows, n, step, desc, stable);
    case DType::S8: return sortOf<I8>(idx.dtype, rows, n, step, desc, stable);
    case DType::S16: return sortOf<I16>(idx.dtype, rows, n, step, desc, stable);
    case DType::S32: return sortOf<I32>(idx.dtype, rows, n, step, desc, stable);
    default: return sortOf<I64>(idx.dtype, rows, n, step, desc, stable);
  }
}

}  // namespace detail
}  // namespace bpurt
