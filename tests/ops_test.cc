// bpurt::ops::gemmS8S32 on the board: exactness on both devices, and timing.
//
//   bpurt_ops_test check            every case below, on the CPU and on the BPU, against a plain
//                                   int64 reference (spot checks on the largest); exit 1 on a
//                                   difference
//   bpurt_ops_test time M K N [n]   median of n calls (default 9) on each device, and the estimate
//   bpurt_ops_test sweep            the CPU / BPU crossover: cubes and the usual shapes, both
//                                   devices, JSON lines
//
// The kernel pack is looked for as the library does ($BPURT_OPS_DIR, then <libdir>/../share/
// bpurt/ops). With it missing, `check` checks the CPU and that asking for the BPU throws.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "bpurt/bpurt.h"

using bpurt::ops::Device;

namespace {

int failures = 0;

struct Mat {
  std::vector<int8_t> mem;
  int8_t* p = nullptr;   // first element (may be misaligned on purpose)
  int64_t rows = 0, cols = 0, ld = 0;
};

enum class Fill { Random, MinMin, MinMax, MaxMax, Alternate, Sparse };

Mat make(int64_t rows, int64_t cols, int64_t pad, int64_t misalign, Fill f, std::mt19937_64& rng, bool rhs) {
  Mat m;
  m.rows = rows; m.cols = cols; m.ld = cols + pad;
  m.mem.assign(size_t(std::max<int64_t>(rows * m.ld, 1) + misalign + 64), int8_t(0x5a));  // padding: junk
  m.p = m.mem.data() + misalign;
  std::uniform_int_distribution<int> u(-128, 127);
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t c = 0; c < cols; ++c) {
      int v = 0;
      switch (f) {
        case Fill::Random: v = u(rng); break;
        case Fill::MinMin: v = -128; break;
        case Fill::MinMax: v = rhs ? 127 : -128; break;
        case Fill::MaxMax: v = 127; break;
        case Fill::Alternate: v = ((r + c) & 1) ? 127 : -128; break;
        case Fill::Sparse: v = (u(rng) & 15) == 0 ? u(rng) : 0; break;
      }
      m.p[r * m.ld + c] = int8_t(v);
    }
  return m;
}

int32_t refAt(const Mat& A, const Mat& B, int64_t r, int64_t c) {
  int64_t s = 0;
  for (int64_t k = 0; k < A.cols; ++k) s += int64_t(A.p[r * A.ld + k]) * int64_t(B.p[k * B.ld + c]);
  return int32_t(uint32_t(uint64_t(s)));   // modulo 2^32
}

const char* devName(Device d) { return d == Device::Bpu ? "bpu" : d == Device::Cpu ? "cpu" : "auto"; }

void checkCase(const char* label, int64_t M, int64_t K, int64_t N, Fill fill, int64_t pad, int64_t misalign,
               Device dev, bool full_ref, std::mt19937_64& rng) {
  Mat A = make(M, K, pad, misalign, fill, rng, false);
  Mat B = make(K, N, pad * 3, misalign * 3 % 7, fill, rng, true);
  const int64_t ldc = N + pad;
  std::vector<int32_t> C(size_t(std::max<int64_t>(M * ldc, 1)) + 16, 0x13572468);
  bpurt::ops::GemmOptions o;
  o.device = dev;
  bpurt::ops::gemmS8S32(M, N, K, A.p, A.ld, B.p, B.ld, C.data(), ldc, o);
  const auto& rep = bpurt::ops::lastGemm();
  int64_t bad = 0, checked = 0;
  auto check = [&](int64_t r, int64_t c) {
    ++checked;
    const int32_t want = refAt(A, B, r, c), got = C[size_t(r * ldc + c)];
    if (want != got && bad++ < 3)
      std::printf("  MISMATCH %s [%" PRId64 ",%" PRId64 "]: %d, reference %d\n", label, r, c, got, want);
  };
  if (full_ref) {
    for (int64_t r = 0; r < M; ++r)
      for (int64_t c = 0; c < N; ++c) check(r, c);
  } else {
    std::uniform_int_distribution<int64_t> ur(0, M - 1), uc(0, N - 1);
    for (int i = 0; i < 512; ++i) check(ur(rng), uc(rng));
    for (int64_t r : {int64_t(0), M - 1})
      for (int64_t c : {int64_t(0), N - 1}) check(r, c);
  }
  // Nothing outside the M x N window of C was written (the padding of each row, the tail).
  int64_t stray = 0;
  for (int64_t r = 0; r < M; ++r)
    for (int64_t c = N; c < ldc; ++c) stray += C[size_t(r * ldc + c)] != 0x13572468;
  for (size_t i = size_t(M * ldc); i < C.size(); ++i) stray += C[i] != 0x13572468;
  const bool empty = M == 0 || N == 0 || K == 0;   // nothing to run: reported as the CPU
  const bool ok = bad == 0 && stray == 0 && (dev == Device::Auto || empty || rep.device == dev);
  if (!ok) ++failures;
  std::printf("%s %-26s %6" PRId64 " x %6" PRId64 " x %6" PRId64 "  %-4s -> %-4s %-30s launches %-5" PRId64
              " checked %-9" PRId64 " bad %" PRId64 " stray %" PRId64 "  %.2f ms\n",
              ok ? "ok  " : "FAIL", label, M, K, N, devName(dev), devName(rep.device), rep.tile.c_str(),
              rep.launches, checked, bad, stray, rep.total_ms);
}

int check() {
  std::mt19937_64 rng(20261218);
  const auto& k = bpurt::ops::gemmKernels();
  std::printf("kernels: %s\n", k.found ? (k.path + " (" + k.march + ", " + std::to_string(k.tiles.size()) +
                                         " tiles, " + std::to_string(k.bytes) + " bytes)").c_str()
                                       : k.why_not.c_str());
  std::vector<Device> devs = {Device::Cpu};
  if (k.found) devs.push_back(Device::Bpu);
  else {
    bool threw = false;
    try {
      bpurt::ops::GemmOptions o;
      o.device = Device::Bpu;
      int8_t a = 1, b = 1;
      int32_t c = 0;
      bpurt::ops::gemmS8S32(1, 1, 1, &a, 1, &b, 1, &c, 1, o);
    } catch (const bpurt::Error& e) {
      threw = true;
      std::printf("ok   Device::Bpu without kernels throws: %s\n", e.what());
    }
    if (!threw) ++failures;
  }
  struct Case { const char* label; int64_t M, K, N; Fill fill; int64_t pad, mis; bool full; };
  const std::vector<Case> cases = {
      {"empty M", 0, 64, 64, Fill::Random, 0, 0, true},
      {"empty N", 64, 64, 0, Fill::Random, 0, 0, true},
      {"K = 0", 17, 0, 9, Fill::Random, 3, 0, true},
      {"1x1x1", 1, 1, 1, Fill::MinMin, 0, 0, true},
      {"odd small", 7, 13, 5, Fill::Random, 1, 1, true},
      {"edges of 8", 9, 5, 17, Fill::Random, 2, 3, true},
      {"one tile", 512, 512, 512, Fill::Random, 0, 0, true},
      {"off grid", 513, 1000, 511, Fill::Random, 5, 1, true},
      {"off grid 2", 1000, 1500, 777, Fill::Random, 0, 2, true},
      {"skinny M", 37, 4096, 3000, Fill::Random, 0, 0, true},
      {"tall N small", 2500, 1024, 100, Fill::Random, 4, 0, true},
      {"min x min", 300, 2048, 300, Fill::MinMin, 0, 0, true},
      {"min x max", 300, 2048, 300, Fill::MinMax, 0, 0, true},
      {"alternating", 640, 1536, 640, Fill::Alternate, 0, 0, true},
      {"sparse", 1024, 1024, 1024, Fill::Sparse, 0, 0, false},
      {"K split (10000)", 600, 10000, 700, Fill::Random, 0, 0, true},
      {"K split min x min", 256, 20000, 256, Fill::MinMin, 0, 0, true},
      {"largest exact K", 16, 131071, 16, Fill::MinMin, 0, 0, true},
      {"K past int32 (wraps)", 8, 140000, 8, Fill::MinMin, 0, 0, true},
      {"2048 cube", 2048, 2048, 2048, Fill::Random, 0, 0, false},
      {"4096 x 3000 x 2500", 4096, 3000, 2500, Fill::Random, 7, 1, false},
  };
  for (const auto& c : cases)
    for (Device d : devs) checkCase(c.label, c.M, c.K, c.N, c.fill, c.pad, c.mis, d, c.full, rng);
  // Auto on a few: whatever it picks must be exact too.
  for (const auto& c : {cases[7], cases[9], cases[19]}) checkCase(c.label, c.M, c.K, c.N, c.fill, c.pad, c.mis,
                                                                    Device::Auto, c.full, rng);
  // Bad arguments.
  int threw = 0;
  int8_t a[4] = {}, b[4] = {};
  int32_t cc[4] = {};
  try { bpurt::ops::gemmS8S32(-1, 1, 1, a, 1, b, 1, cc, 1); } catch (const bpurt::Error&) { ++threw; }
  try { bpurt::ops::gemmS8S32(2, 2, 2, a, 1, b, 2, cc, 2); } catch (const bpurt::Error&) { ++threw; }
  std::printf("%s bad arguments throw (%d of 2)\n", threw == 2 ? "ok  " : "FAIL", threw);
  if (threw != 2) ++failures;
  std::printf(failures ? "FAILED: %d\n" : "all exact\n", failures);
  return failures ? 1 : 0;
}

double timeOne(int64_t M, int64_t K, int64_t N, Device d, int n, int threads, std::vector<int8_t>& A,
               std::vector<int8_t>& B, std::vector<int32_t>& C, bpurt::ops::GemmReport* rep) {
  bpurt::ops::GemmOptions o;
  o.device = d;
  o.cpu_threads = threads;
  std::vector<double> t;
  for (int i = 0; i < n + 1; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    bpurt::ops::gemmS8S32(M, N, K, A.data(), K, B.data(), N, C.data(), N, o);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (i > 0) t.push_back(ms);   // the first call loads the pack and allocates
  }
  if (rep) *rep = bpurt::ops::lastGemm();
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

void timeShape(int64_t M, int64_t K, int64_t N, int n, int threads) {
  std::mt19937_64 rng(7);
  std::vector<int8_t> A(size_t(M * K)), B(size_t(K * N));
  for (auto& v : A) v = int8_t(rng());
  for (auto& v : B) v = int8_t(rng());
  std::vector<int32_t> C(size_t(M * N));
  const auto e = bpurt::ops::estimateGemm(M, N, K, threads);
  bpurt::ops::GemmReport rc, rb, ra;
  const double cpu = timeOne(M, K, N, Device::Cpu, n, threads, A, B, C, &rc);
  double bpu = -1, autom = -1;
  if (bpurt::ops::gemmKernels().found) {
    bpu = timeOne(M, K, N, Device::Bpu, n, threads, A, B, C, &rb);
    autom = timeOne(M, K, N, Device::Auto, n, threads, A, B, C, &ra);
  }
  const double ops = 2.0 * M * N * K;
  std::printf("{\"m\":%" PRId64 ",\"k\":%" PRId64 ",\"n\":%" PRId64 ",\"threads\":%d,\"cpu_ms\":%.3f,\"bpu_ms\":%.3f,"
              "\"auto_ms\":%.3f,\"auto\":\"%s\",\"est_cpu\":%.3f,\"est_bpu\":%.3f,\"tile\":\"%s\",\"launches\":%" PRId64
              ",\"bpu_busy_ms\":%.3f,\"stage_ms\":%.3f,\"store_ms\":%.3f,\"wait_ms\":%.3f,"
              "\"cpu_gops\":%.1f,\"bpu_gops\":%.1f}\n",
              M, K, N, threads, cpu, bpu, autom, devName(ra.device), e.cpu_ms, std::isfinite(e.bpu_ms) ? e.bpu_ms : -1.0, rb.tile.c_str(), rb.launches,
              rb.bpu_ms, rb.stage_ms, rb.store_ms, rb.wait_ms, ops / cpu / 1e6, bpu > 0 ? ops / bpu / 1e6 : 0.0);
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "check";
  try {
    if (mode == "check") return check();
    if (mode == "time" && argc >= 5) {
      const int n = argc > 5 ? std::atoi(argv[5]) : 9;
      const int threads = argc > 6 ? std::atoi(argv[6]) : 0;
      timeShape(std::atoll(argv[2]), std::atoll(argv[3]), std::atoll(argv[4]), n, threads);
      return 0;
    }
    if (mode == "sweep") {
      const int threads = argc > 2 ? std::atoi(argv[2]) : 0;
      for (int64_t s : {128, 192, 256, 320, 384, 448, 512, 640, 768, 1024, 1536, 2048, 3072, 4096})
        timeShape(s, s, s, s <= 1024 ? 15 : 5, threads);
      // the shapes of layers: short M (a prefill chunk), wide N, long K
      for (auto mkn : std::vector<std::array<int64_t, 3>>{{32, 4096, 4096}, {128, 4096, 4096}, {128, 2048, 8192},
                                                          {512, 4096, 4096}, {4096, 4096, 128}, {16384, 576, 64},
                                                          {4096, 256, 4096}, {1000, 1000, 1000}})
        timeShape(mkn[0], mkn[1], mkn[2], 7, threads);
      return 0;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  std::fprintf(stderr, "usage: bpurt_ops_test check | time M K N [n [threads]] | sweep [threads]\n");
  return 2;
}
