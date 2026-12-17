// bpurt_reset_test — a graph taken back into use after a run that failed on the BPU.
//
//   bpurt_reset_test <model.hbm> [graph] [--cycles N]
//
// Runs the graph once on random inputs and keeps its outputs. Then, N times: a run with a
// timeout far below the BPU's time for the graph must fail, leave the graph broken() and make
// the next run refuse; reset() must take it back, and a run must give the first outputs again,
// bit for bit. The BPU memory and tasks bpurt holds must be the same at the end as after the
// first run. Exit status 0 when all hold.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "bpurt/bpurt.h"

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
  if (!ok) ++failures;
}

// The elements of a tensor, packed (row padding is left undefined by the BPU).
std::vector<uint8_t> valid(const uint8_t* base, const bpurt::TensorInfo& t) {
  const size_t rank = t.dims.size();
  const size_t elem = bpurt::dtypeSize(t.dtype);
  if (rank == 0) return std::vector<uint8_t>(base, base + t.byte_size);
  std::vector<uint8_t> out;
  std::vector<int64_t> idx(rank, 0);
  for (;;) {
    int64_t off = 0;
    for (size_t d = 0; d < rank; ++d) off += idx[d] * t.strides[d];
    out.insert(out.end(), base + off, base + off + elem);
    size_t d = rank;
    while (d > 0) {
      if (++idx[d - 1] < t.dims[d - 1]) break;
      idx[d - 1] = 0;
      --d;
    }
    if (d == 0) break;
  }
  return out;
}

std::vector<std::vector<uint8_t>> outputs(bpurt::Graph& g) {
  std::vector<std::vector<uint8_t>> v;
  for (size_t i = 0; i < g.numOutputs(); ++i) v.push_back(valid(static_cast<const uint8_t*>(g.outputData(i)), g.output(i)));
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.hbm [graph] [--cycles N]\n", argv[0]);
    return 2;
  }
  std::string path = argv[1], name;
  int cycles = 5;
  for (int i = 2; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--cycles") && i + 1 < argc) cycles = std::atoi(argv[++i]);
    else name = argv[i];
  }
  auto model = bpurt::Model::open(path);
  if (name.empty()) name = model->graphNames().at(0);
  bpurt::Graph g(model, name);
  std::mt19937 rng(7);
  for (size_t i = 0; i < g.numInputs(); ++i) {
    auto* p = static_cast<uint8_t*>(g.inputData(i));
    for (uint64_t k = 0; k < g.input(i).buffer_size; ++k) p[k] = (uint8_t)(rng() & 0x3f);   // small values: no NaN floats
  }
  bpurt::RunOptions clean;
  clean.clean_inputs = true;
  g.run(clean);
  const auto want = outputs(g);
  const double bpuMs = g.lastRun().bpu_ms;
  const uint64_t held = bpurt::allocatedBytes();
  std::printf("%s: first run %.2f ms on the BPU; bpurt holds %.1f MB\n", name.c_str(), bpuMs, held / 1048576.0);
  if (bpuMs < 3.0) {
    std::printf("the BPU takes under 3 ms for this graph: a timeout cannot be provoked reliably; pick a slower one\n");
    return 2;
  }

  for (int c = 0; c < cycles; ++c) {
    bpurt::RunOptions quick = clean;
    quick.timeout_ms = 1;   // far below the BPU's time: the wait gives up, the tasks are cancelled
    bool threw = false;
    std::string why;
    const auto t0 = std::chrono::steady_clock::now();
    try {
      g.run(quick);
    } catch (const bpurt::Error& e) {
      threw = true;
      why = e.what();
    }
    const double failMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    check(threw && g.broken(), "cycle " + std::to_string(c) + ": a run with a 1 ms timeout fails (" + why + ", " +
                                   std::to_string((int)failMs) + " ms) and leaves the graph broken");
    bool refused = false;
    try {
      g.run(clean);
    } catch (const bpurt::Error&) {
      refused = true;
    }
    check(refused, "cycle " + std::to_string(c) + ": a broken graph refuses to run");
    g.reset();
    check(!g.broken(), "cycle " + std::to_string(c) + ": reset() takes it back");
    for (size_t i = 0; i < g.numOutputs(); ++i) std::memset(g.outputData(i), 0x5a, g.output(i).buffer_size);
    for (size_t i = 0; i < g.numOutputs(); ++i) g.outputBuffer(i)->clean();
    g.run(clean);
    check(outputs(g) == want, "cycle " + std::to_string(c) + ": the next run gives the first outputs bit for bit");
  }
  const uint64_t after = bpurt::allocatedBytes();
  check(after == held, "bpurt holds " + std::to_string(after / 1048576.0) + " MB at the end, as after the first run");
  std::printf("%s\n", failures ? "FAILED" : "all held");
  return failures ? 1 : 0;
}
