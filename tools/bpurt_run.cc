// bpurt-run — describe a compiled BPU model, or time it with random inputs.
//
//   bpurt-run info <model.hbm>
//   bpurt-run perf <model.hbm> [--graph NAME] [--iters N] [--warmup N] [--cores K [--any]] [--threads N]
//                              [--trace FILE]
//
// info lists every graph: inputs and outputs, BPU and CPU nodes, the CPU operators, and
// whether bpurt runs it here (and why not), without loading the file into BPU memory.
// perf loads the graph and runs it on random inputs: latency (one run at a time) and
// throughput. With --cores K on a board with several BPU cores, a graph compiled for one core
// runs as K copies, one per core, each on its own stream. With --any the copies are not
// placed: each run goes to the least busy core (GraphOptions::core = kAnyCore).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "bpurt/bpurt.h"

namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void usage() {
  std::fprintf(stderr,
               "usage: bpurt-run info <model.hbm>\n"
               "       bpurt-run perf <model.hbm> [--graph NAME] [--iters N] [--warmup N] [--cores K [--any]] [--threads N]\n"
               "                                  [--trace FILE]\n");
  std::exit(2);
}

std::string dims(const bpurt::TensorInfo& t) {
  std::string s = "[";
  for (size_t k = 0; k < t.dims.size(); ++k) s += (k ? "," : "") + std::to_string(t.dims[k]);
  return s + "]";
}

std::string mb(uint64_t b) {
  char x[32];
  std::snprintf(x, sizeof x, "%.1f MB", b / 1048576.0);
  return x;
}

int info(const std::string& path) {
  const auto graphs = bpurt::Model::describe(path);
  const auto dev = bpurt::device();
  std::printf("%s\nboard: %s, %u BPU core%s\n", path.c_str(), dev.board.c_str(), dev.cores, dev.cores == 1 ? "" : "s");
  for (const auto& g : graphs) {
    std::printf("\ngraph %s: %zu BPU node%s on %zu core%s (%zu tasks), %zu CPU node%s; scratch %s\n", g.name.c_str(),
                g.bpu_nodes, g.bpu_nodes == 1 ? "" : "s", g.cores, g.cores == 1 ? "" : "s", g.bpu_tasks, g.cpu_nodes,
                g.cpu_nodes == 1 ? "" : "s", mb(g.temporary_bytes + g.intermediate_bytes).c_str());
    for (const auto& t : g.inputs) {
      std::printf("  input  %-28s %-4s %s", t.name.c_str(), bpurt::dtypeName(t.dtype), dims(t).c_str());
      bool runtime = false;
      for (int64_t s : t.strides) runtime = runtime || s < 0;
      if (runtime) std::printf("  (row strides given at run time, multiples of %llu)", (unsigned long long)t.alignment);
      std::printf("\n");
    }
    for (const auto& t : g.outputs)
      std::printf("  output %-28s %-4s %s%s\n", t.name.c_str(), bpurt::dtypeName(t.dtype), dims(t).c_str(),
                  t.scales.empty() ? "" : "  (quantised)");
    if (!g.cpu_ops.empty()) {
      std::printf("  CPU operators:");
      for (const auto& op : g.cpu_ops) std::printf(" %s", op.c_str());
      std::printf("\n");
    }
    if (g.unsupported.empty()) {
      std::printf("  runs here: yes\n");
    } else {
      std::printf("  runs here: no\n");
      for (const auto& u : g.unsupported) std::printf("    - %s\n", u.c_str());
    }
  }
  return 0;
}

void randomize(bpurt::Graph& g, std::mt19937& rng) {
  for (size_t i = 0; i < g.numInputs(); ++i) {
    auto b = g.inputBuffer(i);
    auto* p = static_cast<uint8_t*>(b->data());
    // Small bytes: no float NaN or infinity, indices mostly in range.
    for (uint64_t k = 0; k < b->size(); ++k) p[k] = (uint8_t)(rng() & 0x1f);
    b->clean();
  }
}

struct Stats {
  double min = 0, median = 0, mean = 0, max = 0;
};
Stats stats(std::vector<double> v) {
  Stats s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  s.min = v.front();
  s.max = v.back();
  s.median = v[v.size() / 2];
  for (double x : v) s.mean += x;
  s.mean /= v.size();
  return s;
}

int perf(const std::string& path, int argc, char** argv) {
  std::string graph, trace;
  int iters = 100, warmup = 5, threads = 0;
  uint32_t cores = 1;
  bool any = false;
  for (int i = 0; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) usage();
      return argv[++i];
    };
    if (a == "--graph") graph = next();
    else if (a == "--iters") iters = std::max(1, std::atoi(next().c_str()));
    else if (a == "--warmup") warmup = std::max(0, std::atoi(next().c_str()));
    else if (a == "--cores") cores = (uint32_t)std::max(1, std::atoi(next().c_str()));
    else if (a == "--threads") threads = std::atoi(next().c_str());
    else if (a == "--any") any = true;
    else if (a == "--trace") trace = next();
    else usage();
  }
  const auto t0 = Clock::now();
  auto model = bpurt::Model::open(path);
  const double loadMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  if (graph.empty()) graph = model->graphNames().at(0);
  const auto dev = bpurt::device();
  const auto gi = model->info(graph);
  if (cores > 1 && (gi.cores > 1 || cores > dev.cores)) {
    std::fprintf(stderr, "bpurt-run: --cores %u needs a graph compiled for one core and a board with that many cores "
                         "(this graph: %zu, this board: %u)\n", cores, gi.cores, dev.cores);
    return 2;
  }

  std::vector<std::unique_ptr<bpurt::Graph>> gs;
  for (uint32_t c = 0; c < cores; ++c) {
    bpurt::GraphOptions o;
    o.cpu_threads = threads;
    o.core = gi.cores == 1 ? (any ? bpurt::kAnyCore : c) : 0;
    if (c > 0) o.scratch = bpurt::Scratch::create();   // copies run at once: scratch of their own
    gs.push_back(std::make_unique<bpurt::Graph>(model, graph, o));
  }
  std::mt19937 rng(1);
  for (auto& g : gs) {
    randomize(*g, rng);
    g->prepare();
  }
  std::printf("%s, graph %s: loaded in %.1f ms, %s of BPU memory\n", path.c_str(), graph.c_str(), loadMs,
              mb(model->imageBytes()).c_str());
  if (!trace.empty()) bpurt::traceStart(trace);

  // Latency: one run at a time on one graph.
  bpurt::Graph& g = *gs[0];
  for (int k = 0; k < warmup; ++k) g.run();
  std::vector<double> total, bpu, cpu;
  for (int k = 0; k < iters; ++k) {
    g.run();
    total.push_back(g.lastRun().total_ms);
    bpu.push_back(g.lastRun().bpu_ms);
    cpu.push_back(g.lastRun().cpu_ms);
  }
  const Stats st = stats(total), sb = stats(bpu), sc = stats(cpu);
  std::printf("latency  ms: min %.3f  median %.3f  mean %.3f  max %.3f   (BPU %.3f, CPU %.3f median; %d runs)\n", st.min,
              st.median, st.mean, st.max, sb.median, sc.median, iters);

  // Throughput: every copy on its own stream, runs queued back to back.
  std::vector<std::unique_ptr<bpurt::Stream>> ss;
  for (uint32_t c = 0; c < cores; ++c) ss.push_back(std::make_unique<bpurt::Stream>(bpurt::StreamOptions{-1, "core" + std::to_string(c)}));
  const auto s0 = Clock::now();
  std::unique_ptr<std::atomic<uint32_t>[]> used(new std::atomic<uint32_t>[cores]());   // with --any: runs per core
  for (int k = 0; k < iters * (int)cores; ++k) {
    bpurt::Graph* gp = gs[k % cores].get();
    ss[k % cores]->launch(*gp);
    if (any) ss[k % cores]->host([gp, u = used.get(), cores] { ++u[gp->lastRun().core % cores]; });
  }
  for (auto& s : ss) s->synchronize();
  const double secs = std::chrono::duration<double>(Clock::now() - s0).count();
  std::printf("throughput: %.1f runs/s on %u core%s (%d runs in %.3f s)\n", iters * cores / secs, cores, cores == 1 ? "" : "s",
              iters * (int)cores, secs);
  if (any) {
    std::printf("runs per core:");
    for (uint32_t c = 0; c < cores; ++c) std::printf(" %u", used[c].load());
    std::printf("\n");
  }
  if (!trace.empty()) {
    bpurt::traceStop();
    std::printf("trace: %s\n", trace.c_str());
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) usage();
  const std::string cmd = argv[1], path = argv[2];
  try {
    if (cmd == "info") return info(path);
    if (cmd == "perf") return perf(path, argc - 3, argv + 3);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bpurt-run: %s\n", e.what());
    return 1;
  }
  usage();
}
