// bpurt_opencv_test — cv::Mat in BPU memory (include/bpurt/opencv.h), on the board.
//
//   bpurt_opencv_test <model.hbm with an NV12 image input>
//
// Checks: Mats from bpurt::cv::mat() and their ROIs are found in their Buffer at the right
// offset, and their memory goes back when the last Mat on it goes; with the allocator as
// OpenCV's default, Mats OpenCV makes (cv::resize's output) live in BPU memory; an image
// converted by OpenCV straight into Mats bound to the graph (matFor + bindInput) gives the same
// outputs, bit for bit, as the same pixels copied into the graph's own inputs; and a Y plane that
// is a ROI of a wider frame (row stride given at run time) gives them too. Exit 0 when all hold.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "bpurt/bpurt.h"
#include "bpurt/opencv.h"

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
  if (!ok) ++failures;
}

// Every output's elements, packed (row padding is left undefined by the BPU).
std::vector<std::vector<uint8_t>> outputs(bpurt::Graph& g) {
  std::vector<std::vector<uint8_t>> v;
  for (size_t i = 0; i < g.numOutputs(); ++i) {
    const bpurt::TensorInfo& t = g.output(i);
    const auto* base = static_cast<const uint8_t*>(g.outputData(i));
    const size_t rank = t.dims.size(), es = bpurt::dtypeSize(t.dtype);
    std::vector<uint8_t> o;
    std::vector<int64_t> idx(rank, 0);
    for (bool more = true; more;) {
      int64_t off = 0;
      for (size_t d = 0; d < rank; ++d) off += idx[d] * t.strides[d];
      o.insert(o.end(), base + off, base + off + es);
      size_t d = rank;
      more = false;
      while (d > 0) {
        if (++idx[d - 1] < t.dims[d - 1]) {
          more = true;
          break;
        }
        idx[d - 1] = 0;
        --d;
      }
    }
    v.push_back(std::move(o));
  }
  return v;
}

// The image inputs of an NV12 graph: the Y plane [.., H, W, 1] and the UV plane [.., H/2, W/2, 2].
struct Planes {
  size_t y = 0, uv = 1;
  int h = 0, w = 0;
};
Planes planesOf(bpurt::Graph& g) {
  Planes p;
  if (g.numInputs() != 2) throw bpurt::Error("the model needs one NV12 image input (two planes)");
  const auto& a = g.input(0).dims;
  const auto& b = g.input(1).dims;
  if (a.back() == 2) std::swap(p.y, p.uv);
  const auto& y = p.y == 0 ? a : b;
  p.h = (int)y[y.size() - 3];
  p.w = (int)y[y.size() - 2];
  (void)b;
  return p;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.hbm (with an NV12 input)\n", argv[0]);
    return 2;
  }
  // ---- allocation
  {
    const uint64_t before = bpurt::allocatedBytes();
    {
      cv::Mat m = bpurt::cv::mat(480, 640, CV_8UC3);
      auto [b, off] = bpurt::cv::bufferOf(m);
      check(off == 0 && b->size() >= 480u * 640u * 3u, "mat(): a 640x480 BGR Mat in a Buffer of its own");
      cv::Mat roi = m(cv::Rect(10, 20, 100, 50));
      auto [b2, off2] = bpurt::cv::bufferOf(roi);
      check(b2 == b && off2 == 20 * m.step[0] + 10 * 3, "a ROI of it is found in the same Buffer at its offset");
      bool threw = false;
      try {
        cv::Mat plain(10, 10, CV_8U);
        bpurt::cv::bufferOf(plain);
      } catch (const bpurt::Error&) {
        threw = true;
      }
      check(threw, "a Mat in ordinary memory is refused");
      m.release();
      check(bpurt::allocatedBytes() > before, "the memory stays while a ROI holds it");
    }
    check(bpurt::allocatedBytes() == before, "and goes back with the last Mat on it");

    cv::MatAllocator* old = cv::Mat::getDefaultAllocator();
    cv::Mat::setDefaultAllocator(bpurt::cv::allocator());
    cv::Mat src(240, 320, CV_8UC3, cv::Scalar(10, 20, 30)), dst;
    cv::resize(src, dst, cv::Size(640, 480));
    bool inBpu = true;
    try {
      bpurt::cv::bufferOf(dst);
    } catch (const bpurt::Error&) {
      inBpu = false;
    }
    cv::Mat::setDefaultAllocator(old);
    check(inBpu && dst.at<cv::Vec3b>(100, 100) == cv::Vec3b(10, 20, 30),
          "with the allocator as OpenCV's default, cv::resize's output lives in BPU memory");
  }

  // ---- a graph reading Mats OpenCV wrote
  auto model = bpurt::Model::open(argv[1]);
  const std::string name = model->graphNames().at(0);
  bpurt::GraphOptions own;
  own.scratch = bpurt::Scratch::create();
  bpurt::Graph g(model, name, own), ref(model, name);
  const Planes p = planesOf(g);
  std::printf("%s: NV12 %dx%d (Y input %zu, UV input %zu)\n", name.c_str(), p.w, p.h, p.y, p.uv);

  cv::Mat frame(p.h, p.w, CV_8UC3);
  std::mt19937 rng(3);
  for (int r = 0; r < frame.rows; ++r)
    for (int c = 0; c < frame.cols; ++c)
      frame.at<cv::Vec3b>(r, c) = cv::Vec3b((uint8_t)(r + c), (uint8_t)(rng() & 0xff), (uint8_t)(r * 3));
  cv::Mat i420;
  cv::cvtColor(frame, i420, cv::COLOR_BGR2YUV_I420);   // Y (h rows), then U, then V (h/4 rows each)
  const cv::Mat yPlane = i420.rowRange(0, p.h);
  const cv::Mat u = i420.rowRange(p.h, p.h + p.h / 4).reshape(1, p.h / 2);
  const cv::Mat v = i420.rowRange(p.h + p.h / 4, p.h + p.h / 2).reshape(1, p.h / 2);

  // Through Mats in BPU memory: OpenCV writes the graph's input bytes directly.
  cv::Mat yMat = bpurt::cv::matFor(g.input(p.y)), uvMat = bpurt::cv::matFor(g.input(p.uv));
  yPlane.copyTo(yMat);
  cv::merge(std::vector<cv::Mat>{u, v}, uvMat);   // interleaved UV, written in place
  check(bpurt::cv::bufferOf(uvMat).first != nullptr, "cv::merge wrote into the UV Mat in place");
  bpurt::cv::bindInput(g, p.y, yMat);
  bpurt::cv::bindInput(g, p.uv, uvMat);
  bpurt::RunOptions o;
  o.clean_inputs = true;
  g.run(o);
  const auto got = outputs(g);

  // The reference: the same pixels copied into the graph's own inputs, at their own strides.
  auto fill = [&](size_t i, const cv::Mat& plane) {
    const auto st = ref.inputStrides(i);
    const int64_t row = st[st.size() - 3];
    auto* dst = static_cast<uint8_t*>(ref.inputData(i));
    for (int r = 0; r < plane.rows; ++r) std::memcpy(dst + r * row, plane.ptr(r), plane.cols * plane.elemSize());
  };
  cv::Mat uvPacked;
  cv::merge(std::vector<cv::Mat>{u, v}, uvPacked);
  fill(p.y, yPlane);
  fill(p.uv, uvPacked);
  ref.run(o);
  const auto want = outputs(ref);
  check(got == want, "outputs from Mats OpenCV wrote equal those from copied pixels, bit for bit");

  // The Y plane as a ROI of a wider frame: its row stride is set from the Mat.
  cv::Mat wide = bpurt::cv::mat(p.h, p.w + 64, CV_8UC1);
  cv::Mat yRoi = wide(cv::Rect(0, 0, p.w, p.h));
  yPlane.copyTo(yRoi);
  bool took = true;
  try {
    bpurt::cv::bindInput(g, p.y, yRoi);
    g.run(o);
  } catch (const bpurt::Error& e) {
    took = false;
    std::printf("       %s\n", e.what());
  }
  check(took && outputs(g) == want, "a Y plane with rows of " + std::to_string(wide.step[0]) +
                                        " bytes (a ROI) gives the same outputs");

  std::printf("%s\n", failures ? "FAILED" : "all held");
  return failures ? 1 : 0;
}
