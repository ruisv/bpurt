// bpurt with OpenCV: cv::Mat images whose pixels are BPU memory, so OpenCV writes them in place
// and a graph reads the same bytes — no copy between the two, like cv::cuda::GpuMat without the
// upload. Header-only; include it after OpenCV's core header. bpurt itself does not link OpenCV.
//
//   #include <opencv2/imgproc.hpp>
//   #include <bpurt/opencv.h>
//
//   cv::Mat in = bpurt::cv::matFor(g.input(0));   // the input's own layout, padding included
//   cv::resize(frame, in, in.size());             // OpenCV writes BPU memory directly
//   bpurt::cv::bindInput(g, 0, in);               // the graph reads those bytes
//   bpurt::RunOptions o;
//   o.clean_inputs = true;                        // write the CPU's caches back first
//   g.run(o);
//
// Any cv::Mat made by allocator() lives in BPU memory: mat(), matFor(), or a Mat whose
// `allocator` was set before create() (cv::Mat::setDefaultAllocator(bpurt::cv::allocator())
// makes every new Mat one). Views of such a Mat (ROIs, rows) share its memory; bufferOf() finds
// it for any of them. The CPU caches are the one thing to mind: clean() after the CPU wrote a
// Mat the BPU reads, invalidate() after the BPU wrote one the CPU reads (Graph::run does both
// for the tensors bound to the graph, with RunOptions::clean_inputs).
#pragma once

#include <opencv2/core.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bpurt/runtime.h"

namespace bpurt {
namespace cv {

namespace detail {

// Every Mat made through it holds a Buffer; the Buffer goes when the last Mat sharing it does.
class Allocator final : public ::cv::MatAllocator {
  static constexpr size_t kAutoStep = 0x7fffffff;   // CV_AUTOSTEP, which OpenCV 4 keeps in its C API headers

 public:
  ::cv::UMatData* allocate(int dims, const int* sizes, int type, void* data0, size_t* step, ::cv::AccessFlag flags,
                           ::cv::UMatUsageFlags usage) const override {
    (void)flags;
    (void)usage;
    size_t total = CV_ELEM_SIZE(type);
    for (int i = dims - 1; i >= 0; --i) {
      if (step) {
        if (data0 && step[i] != kAutoStep) {
          if (total > step[i]) throw Error("bpurt::cv: a step smaller than the row it holds");
          total = step[i];
        } else {
          step[i] = total;
        }
      }
      total *= (size_t)sizes[i];
    }
    auto* u = new ::cv::UMatData(this);
    u->size = total;
    if (data0) {   // memory the caller gives: wrapped as it is, as OpenCV's own allocator does
      u->data = u->origdata = static_cast<uchar*>(data0);
      u->flags |= ::cv::UMatData::USER_ALLOCATED;
      return u;
    }
    auto buf = Buffer::create(total ? total : 1);
    u->data = u->origdata = static_cast<uchar*>(buf->data());
    u->userdata = new std::shared_ptr<Buffer>(std::move(buf));
    return u;
  }
  bool allocate(::cv::UMatData* u, ::cv::AccessFlag, ::cv::UMatUsageFlags) const override { return u != nullptr; }
  void deallocate(::cv::UMatData* u) const override {
    if (!u) return;   // OpenCV calls this with both reference counts at zero
    if (!(u->flags & ::cv::UMatData::USER_ALLOCATED)) delete static_cast<std::shared_ptr<Buffer>*>(u->userdata);
    delete u;
  }
};

inline int cvDepth(DType t) {
  switch (t) {
    case DType::U8: return CV_8U;
    case DType::S8: return CV_8S;
    case DType::U16: return CV_16U;
    case DType::S16: return CV_16S;
    case DType::S32: return CV_32S;
    case DType::F16: return CV_16F;
    case DType::F32: return CV_32F;
    case DType::F64: return CV_64F;
    default: throw Error(std::string("bpurt::cv: no OpenCV depth for ") + dtypeName(t));
  }
}

}  // namespace detail

/// The allocator whose Mats live in BPU memory. One per process; never destroyed.
inline ::cv::MatAllocator* allocator() {
  static detail::Allocator* a = new detail::Allocator;
  return a;
}

/// A rows x cols Mat of `type` (CV_8UC3, ...) in BPU memory, rows packed.
inline ::cv::Mat mat(int rows, int cols, int type) {
  ::cv::Mat m;
  m.allocator = allocator();
  m.create(rows, cols, type);
  return m;
}

/// A Mat over BPU memory laid out as a graph's tensor: an image tensor [N=1, H, W, C] (or
/// [H, W, C], [H, W]) becomes an H x W Mat of C channels with the tensor's own row stride, so
/// it binds to the tensor as it is (bindInput below). Tensors with strides given at run time
/// get the tightest rows; set the graph's strides from the Mat's step when binding.
inline ::cv::Mat matFor(const TensorInfo& t) {
  std::vector<int64_t> d = t.dims, s = t.strides;
  while (d.size() > 2 && d.front() == 1) {   // drop a leading batch of one
    d.erase(d.begin());
    s.erase(s.begin());
  }
  if (d.size() == 2) {   // [H, W]: one channel
    d.push_back(1);
    s.push_back((int64_t)dtypeSize(t.dtype));
  }
  if (d.size() != 3) throw Error("bpurt::cv::matFor: " + t.name + " is not an image tensor");
  const int64_t es = (int64_t)dtypeSize(t.dtype);
  if (s[2] >= 0 && s[2] != es) throw Error("bpurt::cv::matFor: " + t.name + " has channels that are not packed");
  if (s[1] >= 0 && s[1] != d[2] * es) throw Error("bpurt::cv::matFor: " + t.name + " has pixels that are not packed");
  const size_t row = s[0] >= 0 ? (size_t)s[0] : (size_t)(d[1] * d[2] * es);
  const uint64_t bytes = std::max<uint64_t>(t.buffer_size, t.offset + row * (uint64_t)d[0]);
  ::cv::Mat whole;   // the BPU memory, owned through the allocator
  whole.allocator = allocator();
  whole.create(1, (int)bytes, CV_8U);
  ::cv::Mat m((int)d[0], (int)d[1], CV_MAKETYPE(detail::cvDepth(t.dtype), (int)d[2]), whole.data + t.offset, row);
  // m is a header over those bytes; share whole's owner, so they live as long as any Mat on them.
  m.allocator = allocator();
  m.u = whole.u;
  CV_XADD(&m.u->refcount, 1);
  return m;
}

/// The Buffer a Mat's pixels lie in, and the offset of its first pixel in it. Throws for a Mat
/// in ordinary memory.
inline std::pair<std::shared_ptr<Buffer>, uint64_t> bufferOf(const ::cv::Mat& m) {
  uint64_t off = 0;
  auto b = Buffer::containing(m.data, &off);
  if (!b) throw Error("bpurt::cv::bufferOf: this Mat is not in BPU memory (make it with bpurt::cv::mat or matFor)");
  const uint64_t span = m.empty() ? 0 : (uint64_t)(m.dataend - m.datastart) - (uint64_t)(m.data - m.datastart);
  if (span > b->size() - off) throw Error("bpurt::cv::bufferOf: this Mat runs past the end of its BPU buffer");
  return {std::move(b), off};
}

namespace detail {

// Bind Mat `m` to tensor `t` of `g` (an image tensor, see matFor): the shape, element type and
// layout must be the tensor's; strides the tensor takes at run time are set from the Mat.
inline void bind(Graph& g, size_t i, const ::cv::Mat& m, bool output) {
  const TensorInfo& t = output ? g.output(i) : g.input(i);
  std::vector<int64_t> d = t.dims;
  size_t lead = 0;
  while (d.size() - lead > 2 && d[lead] == 1) ++lead;
  const size_t r = d.size() - lead;
  const int64_t ch = r == 3 ? d[lead + 2] : 1;
  if (r != 2 && r != 3) throw Error("bpurt::cv: " + t.name + " is not an image tensor");
  if (m.dims != 2 || m.rows != d[lead] || m.cols != d[lead + 1] || m.channels() != ch ||
      m.depth() != cvDepth(t.dtype))
    throw Error("bpurt::cv: the Mat is not shaped as " + t.name);
  const int64_t es = (int64_t)dtypeSize(t.dtype);
  // Strides the Mat has, in the tensor's dimensions: [.., rows, pixels(, channels)].
  std::vector<int64_t> have(d.size(), 0);
  have[lead] = (int64_t)m.step[0];
  have[lead + 1] = ch * es;
  if (r == 3) have[lead + 2] = es;
  for (size_t k = 0; k < lead; ++k) have[k] = (int64_t)m.step[0] * m.rows;
  bool runtime = false;
  for (size_t k = 0; k < d.size(); ++k) {
    if (t.strides[k] < 0) runtime = true;
    else if (d[k] > 1 && t.strides[k] != have[k])
      throw Error("bpurt::cv: " + t.name + " is laid out with other strides than the Mat; make it with matFor()");
  }
  if (runtime) {
    if (output) throw Error("bpurt::cv: " + t.name + " is an output with strides given at run time");
    std::vector<int64_t> st = t.strides;
    for (size_t k = 0; k < st.size(); ++k)
      if (st[k] < 0) st[k] = have[k];
    g.setInputStrides(i, st);
  }
  auto [b, off] = bufferOf(m);
  if (off < t.offset) throw Error("bpurt::cv: " + t.name + " starts further into its buffer than the Mat does");
  if (output) g.bindOutput(i, b, off - t.offset);
  else g.bindInput(i, b, off - t.offset);
}

}  // namespace detail

/// Bind a Mat in BPU memory to input `i` of `g` without a copy (see detail::bind for the rules).
inline void bindInput(Graph& g, size_t i, const ::cv::Mat& m) { detail::bind(g, i, m, false); }
/// Bind a Mat in BPU memory to output `i` of `g`: the graph writes its pixels.
inline void bindOutput(Graph& g, size_t i, const ::cv::Mat& m) { detail::bind(g, i, m, true); }

/// Write the CPU's caches over a Mat's pixels back (after the CPU wrote them).
inline void clean(const ::cv::Mat& m) {
  auto [b, off] = bufferOf(m);
  b->clean(off, (uint64_t)(m.dataend - m.data));
}
/// Drop the CPU's cache lines over a Mat's pixels (after the BPU wrote them).
inline void invalidate(const ::cv::Mat& m) {
  auto [b, off] = bufferOf(m);
  b->invalidate(off, (uint64_t)(m.dataend - m.data));
}

}  // namespace cv
}  // namespace bpurt
