// bpurt::ops::gemmS8S32 — the dispatcher: the kernel pack, the choice between the BPU and the
// CPU, and the tile pipeline on the BPU.
//
// A plan uses one tile shape Tm x Kc x Tn from the pack: C is cut into Tm x Tn blocks, and K
// into chunks of Kc (the last one of the smallest rung that holds the rest). A and B are copied
// into BPU memory once, tile by tile and zero-padded ("staging"), so that every tile the BPU
// reads is one contiguous block. The tiles then run back to back on two copies of the graph:
// while the BPU computes one, the CPU copies the previous one into C, adding it to what the
// earlier chunks of K left there. Sums stay exact: each tile is exact (K per tile is at most a
// few thousand), and the CPU adds tiles in int32, modulo 2^32 like the products.
#include <dlfcn.h>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "bpurt/ops.h"
#include "bpurt/runtime.h"
#include "bpurt/stream.h"
#include "ops_internal.h"

namespace bpurt {
namespace ops {

using detail::parallelFor;
using detail::poolFor;
using detail::threadsFor;

namespace {

// ---------------------------------------------------------------- cost model
// Measured on an RDK S100P (performance mode, six threads): the CPU kernel runs at about 105 G
// int8 ops per second and thread on large products; copies into and out of BPU memory at about
// 2.5 GB/s per thread, 15 GB/s at most. A tile without a measured time is estimated from its
// shape.
constexpr double kCpuOpsPerMsPerThread = 105e6;
constexpr double kCopyBytesPerMsPerThread = 2.5e6, kCopyBytesPerMsMax = 15e6;
constexpr double kCallMs = 0.02;     // locks and the first wait
constexpr double kLaunchMs = 0.065;  // CPU time per tile: bindings, submit, the wait's bookkeeping

double copyRate(int threads) { return std::min(kCopyBytesPerMsPerThread * threads, kCopyBytesPerMsMax); }

double tileEstimate(int64_t m, int64_t k, int64_t n) {
  const double in = double(m * k + k * n), out = double(m * n) * 4, mac = double(m) * k * n;
  return 0.15 + in / 30e6 + out / 40e6 + mac / 6e9;
}

bool fileExists(const std::string& p) {
  struct stat st{};
  return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string libDir() {
  Dl_info info{};
  if (dladdr(reinterpret_cast<void*>(&gemmKernels), &info) && info.dli_fname) {
    std::string p = info.dli_fname;
    const size_t s = p.rfind('/');
    return s == std::string::npos ? "." : p.substr(0, s);
  }
  return {};
}

// "gemm_s8s32_<m>x<k>x<n>"
bool parseName(const std::string& g, int64_t* m, int64_t* k, int64_t* n) {
  long long a = 0, b = 0, c = 0;
  char tail = 0;
  if (std::sscanf(g.c_str(), "gemm_s8s32_%lldx%lldx%lld%c", &a, &b, &c, &tail) != 3) return false;
  *m = a; *k = b; *n = c;
  return a > 0 && b > 0 && c > 0;
}

// The measured times from the manifest: one graph object per line, {"graph": ..., "ms": ...}.
std::map<std::string, double> manifestTimes(const std::string& json) {
  std::map<std::string, double> out;
  std::ifstream f(json);
  std::string line;
  while (std::getline(f, line)) {
    const size_t g = line.find("\"graph\": \"");
    const size_t t = line.find("\"ms\": ");
    if (g == std::string::npos || t == std::string::npos) continue;
    const size_t b = g + 10, e = line.find('"', b);
    if (e == std::string::npos) continue;
    out[line.substr(b, e - b)] = std::atof(line.c_str() + t + 6);
  }
  return out;
}

GemmKernels findKernels() {
  GemmKernels k;
  std::vector<std::string> dirs;
  if (const char* e = std::getenv("BPURT_OPS_DIR")) dirs.push_back(e);
  const std::string lib = libDir();
  if (!lib.empty()) dirs.push_back(lib + "/../share/bpurt/ops");
  std::vector<std::string> marches;
  try {
    marches = device().marches;
  } catch (const std::exception& e) {
    k.why_not = std::string("this board's march is unknown: ") + e.what();
    return k;
  }
  // The S600's tensor engine keeps about 16 significant bits once a sum passes 2^16 (measured,
  // with s32 and f32 outputs alike), so a nash-p pack could not give exact sums: none is looked for.
  marches.erase(std::remove(marches.begin(), marches.end(), std::string("nash-p")), marches.end());
  if (marches.empty()) {
    k.why_not = "the BPU of this board (nash-p, the S600) does not keep int32 sums exact; bpurt::ops "
                "runs on the CPU here";
    return k;
  }
  std::string looked;
  for (const auto& d : dirs) {
    for (const auto& m : marches) {
      std::string tag = m;
      tag.erase(std::remove(tag.begin(), tag.end(), '-'), tag.end());
      const std::string hbm = d + "/gemm_" + tag + ".hbm";
      looked += (looked.empty() ? "" : ", ") + hbm;
      if (!fileExists(hbm)) continue;
      std::vector<GraphInfo> graphs;
      try {
        graphs = Model::describe(hbm);
      } catch (const std::exception& e) {
        looked += std::string(" (unreadable: ") + e.what() + ")";
        continue;
      }
      const std::string json = hbm.substr(0, hbm.size() - 4) + ".json";
      const auto times = manifestTimes(json);
      for (const auto& g : graphs) {
        GemmKernels::Tile t;
        t.graph = g.name;
        if (!g.unsupported.empty() || !parseName(g.name, &t.m, &t.k, &t.n)) continue;
        const auto it = times.find(g.name);
        t.ms = it != times.end() && it->second > 0 ? it->second : tileEstimate(t.m, t.k, t.n);
        k.tiles.push_back(t);
      }
      if (k.tiles.empty()) {
        looked += " (no tile runs here)";
        continue;
      }
      struct stat st{};
      ::stat(hbm.c_str(), &st);
      k.found = true;
      k.path = hbm;
      k.march = m;
      k.bytes = uint64_t(st.st_size);
      return k;
    }
  }
  k.why_not = dirs.empty() || looked.empty()
                  ? "no directory to look in: set BPURT_OPS_DIR"
                  : "no kernel pack for this board; looked for " + looked +
                        " (set BPURT_OPS_DIR to the directory holding gemm_<march>.hbm)";
  return k;
}

const GemmKernels& kernels() {
  static std::once_flag once;
  static GemmKernels k;
  std::call_once(once, [] { k = findKernels(); });
  return k;
}

// ---------------------------------------------------------------- plans
struct Plan {
  const GemmKernels::Tile* full = nullptr;   // the tile for the full chunks of K
  const GemmKernels::Tile* rest = nullptr;   // the tile for what is left (nullptr: none)
  int64_t tm = 0, tn = 0, kc = 0, full_chunks = 0, rest_k = 0;   // rest_k: real K of the last chunk
  int64_t bm = 0, bn = 0;
  double bpu_ms = 0, total_ms = std::numeric_limits<double>::infinity();
  int64_t chunks() const { return full_chunks + (rest ? 1 : 0); }
  int64_t kStaged() const { return full_chunks * kc + (rest ? rest->k : 0); }
  int64_t launches() const { return bm * bn * chunks(); }
};

Plan bestPlan(int64_t M, int64_t N, int64_t K, int threads) {
  const auto& kk = kernels();
  Plan best;
  if (!kk.found) return best;
  static const double cores = [] {
    try {
      return double(std::max<uint32_t>(1, device().cores));
    } catch (...) {
      return 1.0;
    }
  }();
  const double rate = copyRate(threads);
  for (const auto& t : kk.tiles) {
    // t is the tile of the full chunks; the rest takes the smallest rung of the same Tm x Tn
    // that holds it.
    Plan p;
    p.tm = t.m; p.tn = t.n; p.kc = t.k; p.full = &t;
    p.full_chunks = K / t.k;
    const int64_t r = K % t.k;
    if (p.full_chunks == 0) {
      // K fits in one chunk: only the smallest rung that holds it is worth trying.
      const GemmKernels::Tile* smallest = nullptr;
      for (const auto& u : kk.tiles)
        if (u.m == t.m && u.n == t.n && u.k >= K && (!smallest || u.k < smallest->k)) smallest = &u;
      if (smallest != &t) continue;
      p.full_chunks = 1;
      p.rest_k = 0;
    } else if (r > 0) {
      for (const auto& u : kk.tiles)
        if (u.m == t.m && u.n == t.n && u.k >= r && (!p.rest || u.k < p.rest->k)) p.rest = &u;
      if (!p.rest) continue;
      p.rest_k = r;
    }
    p.bm = (M + t.m - 1) / t.m;
    p.bn = (N + t.n - 1) / t.n;
    p.bpu_ms = double(p.bm * p.bn) * (p.full_chunks * t.ms + (p.rest ? p.rest->ms : 0));
    // The pipeline: the first block of A and panel of B are copied before anything runs; then
    // each tile runs while the CPU copies the next block / panel and stores the tile before;
    // the last tile is stored after it ends.
    const double L = double(p.launches());
    const double first = double(t.m + t.n) * p.kStaged() / rate;
    const double staged = double(p.bm * t.m + p.bn * t.n) * p.kStaged() / rate - first;
    const double store = double(std::min(M, t.m * p.bm)) * std::min(N, t.n * p.bn) * 4 * p.chunks() *
                         (p.chunks() > 1 ? 1.5 : 1.0) / rate;
    const double b = p.bpu_ms / L, u = (staged + store) / L + kLaunchMs;
    p.total_ms = kCallMs + first + b + (L - 1) * std::max(b / cores, u) + store / L;
    if (p.total_ms < best.total_ms) best = p;
  }
  return best;
}

double cpuEstimate(int64_t M, int64_t N, int64_t K, int threads) {
  const double ops = 2.0 * M * N * K;
  const double pack = double(M * K + K * N) / copyRate(threads);
  return 0.01 + pack + ops / (kCpuOpsPerMsPerThread * threads);
}

// ---------------------------------------------------------------- the BPU state
// Tiles in flight at once: two per BPU core, each with its own copy of the graph (bound to one
// core, so that it holds one set of BPU tasks: the driver has 1022 task ids for every process
// together) and its own output buffer, so that every core always has the next tile queued
// while the CPU stores one.
constexpr int kMaxSlots = 16;

struct Bpu {
  std::mutex mu;   // one call on the BPU at a time
  std::shared_ptr<Model> model;
  uint32_t cores = 1;
  int slots = 2;
  std::map<std::string, std::array<std::unique_ptr<Graph>, kMaxSlots>> graphs;
  std::shared_ptr<Scratch> scratch[kMaxSlots];   // shared by a slot's graphs: they never overlap
  std::shared_ptr<Buffer> a, b, c[kMaxSlots];
};

Bpu& bpu() {
  static Bpu* s = new Bpu;   // never destroyed: bpurt releases BPU memory itself at exit
  return *s;
}

std::shared_ptr<Buffer> ensure(std::shared_ptr<Buffer>& b, uint64_t bytes) {
  if (!b || b->size() < bytes) {
    b.reset();
    b = Buffer::create(std::max<uint64_t>(bytes, 4096));
  }
  return b;
}

Graph& graphFor(Bpu& s, const std::string& name, int slot) {
  auto& pair = s.graphs[name];
  if (!pair[slot]) {
    GraphOptions o;
    if (!s.scratch[slot]) s.scratch[slot] = Scratch::create();
    o.scratch = s.scratch[slot];   // one per slot: the slots run side by side, not in turn
    o.core = uint32_t(slot) % s.cores;   // slots take turns over the cores (one task set each)
    auto g = std::make_unique<Graph>(s.model, name, o);
    // The layout the staging writes: every tensor plain row-major from the binding offset.
    for (size_t i = 0; i < g->numInputs() + g->numOutputs(); ++i) {
      const TensorInfo& t = i < g->numInputs() ? g->input(i) : g->output(i - g->numInputs());
      int64_t want = int64_t(dtypeSize(t.dtype));
      for (size_t d = t.dims.size(); d-- > 0;) {
        if (t.dims[d] > 1 && t.strides[d] != want)
          throw Error("bpurt::ops: " + name + ": " + t.name + " is not plain row-major in this file");
        want *= t.dims[d];
      }
      if (t.offset != 0) throw Error("bpurt::ops: " + name + ": " + t.name + " does not start its buffer");
    }
    pair[slot] = std::move(g);
  }
  return *pair[slot];
}

// ---------------------------------------------------------------- copies, in parallel
struct StageTask {
  int8_t* dst;
  int64_t dcols;
  const int8_t* src;
  int64_t ld, r0, c0, vrows, vcols, rb, re;
};

void stageJob(void* p, uint32_t i) {
  const auto& t = (*static_cast<std::vector<StageTask>*>(p))[i];
  detail::copyWindowS8(t.dst, t.dcols, t.src, t.ld, t.r0, t.c0, t.vrows, t.vcols, t.rb, t.re);
}

// Tile [rows][dcols] at dst from the window of src at (r0, c0), split into row ranges.
void addStage(std::vector<StageTask>& tasks, int8_t* dst, int64_t rows, int64_t dcols, const int8_t* src,
              int64_t ld, int64_t r0, int64_t c0, int64_t vrows, int64_t vcols) {
  const int64_t step = std::max<int64_t>(1, (64 << 10) / std::max<int64_t>(dcols, 1));   // ~64 KB a task
  for (int64_t rb = 0; rb < rows; rb += step)
    tasks.push_back({dst, dcols, src, ld, r0, c0, vrows, vcols, rb, std::min(rows, rb + step)});
}

struct StoreJob {
  int32_t* C;
  int64_t ldc;
  const int32_t* t;
  int64_t tcols;
  bool accumulate;
  int64_t r0, c0, vrows, vcols, step;
};

void storeJob(void* p, uint32_t i) {
  const auto& j = *static_cast<StoreJob*>(p);
  const int64_t rb = int64_t(i) * j.step;
  detail::storeTileS32(j.C, j.ldc, j.t, j.tcols, j.accumulate, j.r0, j.c0, j.vcols, rb,
                       std::min(j.vrows, rb + j.step));
}

double msSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

thread_local GemmReport last;

void runBpu(const Plan& p, int64_t M, int64_t N, int64_t K, const int8_t* A, int64_t lda, const int8_t* B,
            int64_t ldb, int32_t* C, int64_t ldc, int threads, GemmReport& rep) {
  Bpu& s = bpu();
  std::lock_guard<std::mutex> lock(s.mu);
  if (!s.model) {
    s.model = Model::open(kernels().path);
    s.cores = std::max<uint32_t>(1, device().cores);
    s.slots = std::min<int>(kMaxSlots, 2 * int(s.cores));
  }
  cpu::WorkerPool* pool = poolFor(threads);
  const int D = s.slots;

  // Chunks of K: where each starts, its real width, its staged width (the tile's K), the tile.
  struct Chunk {
    int64_t k0, real, staged;
    const GemmKernels::Tile* tile;
  };
  std::vector<Chunk> chunks;
  int64_t k0 = 0;
  for (int64_t c = 0; c < p.full_chunks; ++c) {
    const int64_t real = std::min(p.kc, K - k0);
    chunks.push_back({k0, real, p.kc, p.full});
    k0 += real;
  }
  if (p.rest) chunks.push_back({k0, p.rest_k, p.rest->k, p.rest});
  const int64_t kst = p.kStaged();

  // Staging, as the tiles read it: A as [bm][chunk][Tm][Kc], B as [bn][chunk][Kc][Tn]. A row
  // block of A (or a column panel of B) is copied, all its chunks at once, just before the first
  // tile that reads it: while the BPU runs the tile before.
  const uint64_t ablock = uint64_t(p.tm * kst), bpanel = uint64_t(kst * p.tn);
  const uint64_t cbytes = uint64_t(p.tm * p.tn * 4);
  ensure(s.a, ablock * p.bm);
  ensure(s.b, bpanel * p.bn);
  for (int k = 0; k < D; ++k) ensure(s.c[k], cbytes);
  auto* sa = static_cast<int8_t*>(s.a->data());
  auto* sb = static_cast<int8_t*>(s.b->data());
  std::vector<char> a_done(size_t(p.bm), 0), b_done(size_t(p.bn), 0);
  std::vector<StageTask> tasks;
  double stage_ms = 0, store_ms = 0, wait_ms = 0, bpu_ms = 0;
  auto stage = [&](int64_t i, int64_t j) {
    const auto t0 = std::chrono::steady_clock::now();
    tasks.clear();
    const bool sa_now = !a_done[size_t(i)], sb_now = !b_done[size_t(j)];
    int64_t pre = 0;
    for (const auto& ch : chunks) {
      if (sa_now)
        addStage(tasks, sa + i * ablock + p.tm * pre, p.tm, ch.staged, A, lda, i * p.tm, ch.k0,
                 std::min(p.tm, M - i * p.tm), ch.real);
      if (sb_now)
        addStage(tasks, sb + j * bpanel + pre * p.tn, ch.staged, p.tn, B, ldb, ch.k0, j * p.tn, ch.real,
                 std::min(p.tn, N - j * p.tn));
      pre += ch.staged;
    }
    if (tasks.empty()) return;
    parallelFor(pool, uint32_t(tasks.size()), stageJob, &tasks);
    if (sa_now) s.a->clean(uint64_t(i) * ablock, ablock);
    if (sb_now) s.b->clean(uint64_t(j) * bpanel, bpanel);
    a_done[size_t(i)] = b_done[size_t(j)] = 1;
    stage_ms += msSince(t0);
  };

  // The tiles, D in flight: before a tile goes into a slot, the tile that held it is waited for
  // and stored (in submission order, so the chunks of K of a block are added in order); after
  // it is submitted, the CPU stages what the next tile reads.
  struct Launch {
    Graph* g = nullptr;
    int slot = 0;
    int64_t i = 0, j = 0;
    bool first = true;   // the first chunk of K for this block: store, not add
    std::chrono::steady_clock::time_point submitted;
  };
  std::vector<Launch> ring(static_cast<size_t>(D));
  RunOptions ro;   // inputs are cleaned as they are staged; wait() invalidates the output
  auto finish = [&](const Launch& l) {
    const auto t0 = std::chrono::steady_clock::now();
    l.g->wait();
    const auto t1 = std::chrono::steady_clock::now();
    wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    bpu_ms += std::chrono::duration<double, std::milli>(t1 - l.submitted).count();
    StoreJob sj{C, ldc, static_cast<const int32_t*>(s.c[l.slot]->data()), p.tn, !l.first,
                l.i * p.tm, l.j * p.tn, std::min(p.tm, M - l.i * p.tm), std::min(p.tn, N - l.j * p.tn), 0};
    sj.step = std::max<int64_t>(8, (sj.vrows + 4 * threads - 1) / (4 * threads));
    parallelFor(pool, uint32_t((sj.vrows + sj.step - 1) / sj.step), storeJob, &sj);
    store_ms += msSince(t1);
  };
  const int64_t nc = int64_t(chunks.size()), total = p.bm * p.bn * nc;
  stage(0, 0);
  for (int64_t l = 0; l < total; ++l) {
    const int slot = int(l % D);
    if (l >= D) finish(ring[size_t(slot)]);
    const int64_t i = l / (p.bn * nc), j = l / nc % p.bn, c = l % nc;
    int64_t pre_k = 0;
    for (int64_t u = 0; u < c; ++u) pre_k += chunks[size_t(u)].staged;
    Graph& g = graphFor(s, chunks[size_t(c)].tile->graph, slot);
    g.bindInput(0, s.a, uint64_t(i) * ablock + uint64_t(p.tm * pre_k));
    g.bindInput(1, s.b, uint64_t(j) * bpanel + uint64_t(pre_k * p.tn));
    g.bindOutput(0, s.c[slot], 0);
    const auto now = std::chrono::steady_clock::now();
    g.submit(ro);
    ring[size_t(slot)] = Launch{&g, slot, i, j, c == 0, now};
    if (l + 1 < total) stage((l + 1) / (p.bn * nc), (l + 1) / nc % p.bn);
  }
  for (int64_t l = std::max<int64_t>(0, total - D); l < total; ++l) finish(ring[size_t(l % D)]);
  rep.bpu_ms = bpu_ms;
  rep.stage_ms = stage_ms;
  rep.store_ms = store_ms;
  rep.wait_ms = wait_ms;
}

}  // namespace

const GemmKernels& gemmKernels() { return kernels(); }

const GemmReport& lastGemm() { return last; }

GemmEstimate estimateGemm(int64_t M, int64_t N, int64_t K, int cpu_threads) {
  const int threads = threadsFor(cpu_threads);
  GemmEstimate e;
  const Plan p = bestPlan(M, N, K, threads);
  e.bpu_ms = p.total_ms;
  if (p.full) {
    e.tile = p.full->graph;
    e.launches = p.launches();
  }
  e.cpu_ms = cpuEstimate(M, N, K, threads);
  return e;
}

void releaseGemmBuffers() {
  Bpu& s = bpu();
  std::lock_guard<std::mutex> lock(s.mu);
  s.a.reset();
  s.b.reset();
  for (auto& c : s.c) c.reset();
  s.graphs.clear();   // their tasks and their working memory; made again when needed
  for (auto& sc : s.scratch) sc.reset();
}

void gemmS8S32(int64_t M, int64_t N, int64_t K, const int8_t* A, int64_t lda, const int8_t* B, int64_t ldb,
               int32_t* C, int64_t ldc, const GemmOptions& options) {
  const auto t0 = std::chrono::steady_clock::now();
  if (M < 0 || N < 0 || K < 0) throw Error("bpurt::ops::gemmS8S32: a negative size");
  if (M > 0 && N > 0 && (lda < K || ldb < N || ldc < N))
    throw Error("bpurt::ops::gemmS8S32: a leading dimension smaller than its row (lda >= K, ldb >= N, ldc >= N)");
  const int threads = threadsFor(options.cpu_threads);
  GemmReport rep;
  if (options.device == Device::Bpu && !kernels().found)
    throw Error("bpurt::ops::gemmS8S32: the BPU kernels are not installed: " + kernels().why_not);
  Plan plan;
  const double cpu_ms = cpuEstimate(M, N, K, threads);
  bool on_bpu = false;
  if (M > 0 && N > 0 && K > 0 && options.device != Device::Cpu) {
    plan = bestPlan(M, N, K, threads);
    on_bpu = plan.full && (options.device == Device::Bpu || plan.total_ms < cpu_ms);
  }
  if (on_bpu) {
    rep.device = Device::Bpu;
    rep.tile = plan.full->graph;
    rep.launches = plan.launches();
    rep.estimate_ms = plan.total_ms;
    runBpu(plan, M, N, K, A, lda, B, ldb, C, ldc, threads, rep);
  } else {
    rep.device = Device::Cpu;
    rep.estimate_ms = cpu_ms;
    detail::cpuGemmS8S32(M, N, K, A, lda, B, ldb, C, ldc, threads);
  }
  rep.total_ms = msSince(t0);
  last = rep;
}

}  // namespace ops
}  // namespace bpurt
