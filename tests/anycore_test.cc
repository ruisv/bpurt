// bpurt_anycore_test — graphs whose runs pick their core (GraphOptions::core = kAnyCore).
//
//   bpurt_anycore_test <model.hbm> [graph] [--runs N]
//
// A graph on core 0 gives the reference outputs for random inputs. Then 2 x cores graphs with
// kAnyCore, each with its own Scratch and the same inputs, run N times each from their own
// threads, all at once. Every run's outputs must equal the reference bit for bit; on a board
// with several cores every core must have been used, on a board with one every run is on core
// 0. Prints the runs per core and the time. Exit 0 when all hold.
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

void fill(bpurt::Graph& g, uint32_t seed) {
  std::mt19937 rng(seed);
  for (size_t i = 0; i < g.numInputs(); ++i) {
    auto* p = static_cast<uint8_t*>(g.inputData(i));
    for (uint64_t k = 0; k < g.input(i).buffer_size; ++k) p[k] = (uint8_t)(rng() & 0x3f);   // small: no NaN floats
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.hbm [graph] [--runs N]\n", argv[0]);
    return 2;
  }
  std::string path = argv[1], name;
  int runs = 50;
  for (int i = 2; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--runs") && i + 1 < argc) runs = std::atoi(argv[++i]);
    else name = argv[i];
  }
  auto model = bpurt::Model::open(path);
  if (name.empty()) name = model->graphNames().at(0);
  const uint32_t cores = bpurt::device().cores;
  bpurt::RunOptions clean;
  clean.clean_inputs = true;

  bpurt::Graph ref(model, name);
  fill(ref, 9);
  ref.run(clean);
  const std::vector<uint8_t> want = outputs(ref);

  const uint32_t n = 2 * cores;
  std::vector<std::unique_ptr<bpurt::Graph>> gs;
  for (uint32_t k = 0; k < n; ++k) {
    bpurt::GraphOptions o;
    o.core = bpurt::kAnyCore;
    o.scratch = bpurt::Scratch::create();
    gs.push_back(std::make_unique<bpurt::Graph>(model, name, o));
    fill(*gs.back(), 9);
    gs.back()->prepare();
  }
  std::unique_ptr<std::atomic<int>[]> perCore(new std::atomic<int>[cores]());
  std::atomic<int> wrong{0}, failed{0};
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> ts;
  for (uint32_t k = 0; k < n; ++k)
    ts.emplace_back([&, k] {
      try {
        for (int r = 0; r < runs; ++r) {
          gs[k]->run(clean);
          const uint32_t c = gs[k]->lastRun().core;
          if (c < cores) ++perCore[c];
          if (outputs(*gs[k]) != want) ++wrong;
        }
      } catch (const std::exception& e) {
        std::printf("graph %u: %s\n", k, e.what());
        ++failed;
      }
    });
  for (auto& t : ts) t.join();
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  std::printf("%s: %u graphs x %d runs from %u threads on a board with %u core%s, %.3f s (%.1f runs/s)\nruns per core:", name.c_str(),
              n, runs, n, cores, cores == 1 ? "" : "s", secs, n * runs / secs);
  bool allUsed = true;
  for (uint32_t c = 0; c < cores; ++c) {
    std::printf(" %d", perCore[c].load());
    allUsed = allUsed && perCore[c].load() > 0;
  }
  std::printf("\n");
  int fails = 0;
  auto check = [&](bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "[ok]  " : "[FAIL]", what);
    fails += !ok;
  };
  check(failed.load() == 0, "every run completed");
  check(wrong.load() == 0, "every run's outputs equal the reference's bit for bit");
  check(allUsed, cores > 1 ? "every core was used" : "the one core was used");
  std::printf("%s\n", fails ? "FAILED" : "all held");
  return fails ? 1 : 0;
}
