// bpurt_turn_test — two graphs compiled for several cores, run from two threads at once.
//
//   bpurt_turn_test <a.hbm> <b.hbm> [--secs S] [--timeout MS]
//
// The first graph of each file, each with its own Scratch, so that only the BPU orders them.
// After a reference run of each, three rounds of S seconds (default 5), both looping in their
// own thread: both at priority 0 (their nodes may be on the BPU at once), A at 0 and B at 1,
// and A at 0 and B at 2 (one node at a time: see Graph::setPriority). Every run's outputs
// must equal the reference bit for bit, and no run may time out (--timeout, per BPU segment,
// default 3000 ms). Prints the runs of each per second. Exit 0 when all hold.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "bpurt/bpurt.h"

namespace {

using Clock = std::chrono::steady_clock;

// Every output's elements, packed (row padding is left undefined by the BPU).
std::vector<uint8_t> outputs(bpurt::Graph& g) {
  std::vector<uint8_t> o;
  for (size_t i = 0; i < g.numOutputs(); ++i) {
    const bpurt::TensorInfo& t = g.output(i);
    const auto* base = static_cast<const uint8_t*>(g.outputData(i));
    const size_t rank = t.dims.size(), es = bpurt::dtypeSize(t.dtype);
    std::vector<int64_t> idx(rank, 0);
    for (bool more = true; more;) {
      int64_t off = 0;
      for (size_t d = 0; d < rank; ++d) off += idx[d] * t.strides[d];
      o.insert(o.end(), base + off, base + off + es);
      more = false;
      for (size_t d = rank; d > 0; --d) {
        if (++idx[d - 1] < t.dims[d - 1]) {
          more = true;
          break;
        }
        idx[d - 1] = 0;
      }
    }
  }
  return o;
}

struct Side {
  std::shared_ptr<bpurt::Model> model;
  std::unique_ptr<bpurt::Graph> graph;
  std::vector<uint8_t> want;
  std::string name;
};

Side open(const std::string& path, int timeoutMs, uint32_t seed) {
  Side s;
  s.model = bpurt::Model::open(path);
  s.name = s.model->graphNames().at(0);
  bpurt::GraphOptions o;
  o.scratch = bpurt::Scratch::create();
  o.timeout_ms = timeoutMs;
  s.graph = std::make_unique<bpurt::Graph>(s.model, s.name, o);
  bpurt::Graph& g = *s.graph;
  if (g.info().cores < 2) {
    std::fprintf(stderr, "%s: graph %s is compiled for one core\n", path.c_str(), s.name.c_str());
    std::exit(2);
  }
  std::mt19937 rng(seed);
  for (size_t i = 0; i < g.numInputs(); ++i) {
    auto* p = static_cast<uint8_t*>(g.inputData(i));
    for (uint64_t k = 0; k < g.input(i).buffer_size; ++k) p[k] = (uint8_t)(rng() & 0x3f);   // small: no NaN floats
    g.inputBuffer(i)->clean();
  }
  g.run();
  s.want = outputs(g);
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s a.hbm b.hbm [--secs S] [--timeout MS]\n", argv[0]);
    return 2;
  }
  double secs = 5;
  int timeoutMs = 3000;
  for (int i = 3; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--secs") && i + 1 < argc) secs = std::atof(argv[++i]);
    else if (!std::strcmp(argv[i], "--timeout") && i + 1 < argc) timeoutMs = std::atoi(argv[++i]);
  }
  Side a = open(argv[1], timeoutMs, 1), b = open(argv[2], timeoutMs, 2);
  std::printf("[turn] A %s (%zu cores), B %s (%zu cores)\n", a.name.c_str(), a.graph->info().cores, b.name.c_str(),
              b.graph->info().cores);
  bool ok = true;
  for (uint32_t pb : {0u, 1u, 2u, 0u}) {
    a.graph->setPriority(0);
    b.graph->setPriority(pb);
    std::atomic<bool> stop{false};
    struct Count {
      std::atomic<long> runs{0}, wrong{0};
      std::string error;
    } ca, cb;
    auto loop = [&](Side& s, Count& c) {
      try {
        while (!stop) {
          s.graph->run();
          if (outputs(*s.graph) != s.want) ++c.wrong;
          ++c.runs;
        }
      } catch (const std::exception& e) {
        c.error = e.what();
        stop = true;
      }
    };
    const auto t0 = Clock::now();
    std::thread ta(loop, std::ref(a), std::ref(ca)), tb(loop, std::ref(b), std::ref(cb));
    while (!stop && std::chrono::duration<double>(Clock::now() - t0).count() < secs)
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    stop = true;
    ta.join();
    tb.join();
    const double s = std::chrono::duration<double>(Clock::now() - t0).count();
    const bool good = ca.error.empty() && cb.error.empty() && !ca.wrong && !cb.wrong && ca.runs && cb.runs;
    ok = ok && good;
    std::string why;
    if (!ca.error.empty()) why += "; A failed: " + ca.error;
    if (!cb.error.empty()) why += "; B failed: " + cb.error;
    std::printf("[turn] A at 0, B at %u: A %ld runs (%.1f/s), B %ld runs (%.1f/s); different outputs %ld / %ld%s\n", pb,
                ca.runs.load(), ca.runs / s, cb.runs.load(), cb.runs / s, ca.wrong.load(), cb.wrong.load(), why.c_str());
    if (!ca.error.empty() || !cb.error.empty()) {
      // a run that failed on the BPU leaves its graph broken: take it back for the next round
      if (a.graph->broken()) a.graph->reset();
      if (b.graph->broken()) b.graph->reset();
    }
  }
  std::printf("[turn] %s\n", ok ? "all runs right, none timed out" : "FAILED");
  return ok ? 0 : 1;
}
