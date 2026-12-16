// bpurt_stream_test — streams and events (include/bpurt/stream.h) on the board.
//
//   bpurt_stream_test <model.hbm> [graph] [--frames N]
//
// With random inputs, every output of every launch must equal what a plain run() gives for
// the same inputs. Checks: launches on one stream run in order with their own buffers; two
// streams on separate scratches overlap and stay correct; an event recorded on one stream
// holds another; host functions run in order on the stream's thread; a failure is sticky
// (later work skipped, events marked failed, a waiting stream fails too) and synchronize()
// rethrows it once, after which the stream works again. Exit status 0 when all hold.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "bpurt/bpurt.h"

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "[ok]  " : "[FAIL]", what.c_str());
  if (!ok) ++failures;
}

struct Frame {
  std::vector<std::shared_ptr<bpurt::Buffer>> in, out;
};

Frame makeFrame(bpurt::Graph& g, std::mt19937& rng) {
  Frame f;
  for (size_t i = 0; i < g.numInputs(); ++i) {
    auto b = bpurt::Buffer::create(g.input(i).buffer_size);
    auto* p = static_cast<uint8_t*>(b->data());
    for (uint64_t k = 0; k < b->size(); ++k) p[k] = (uint8_t)(rng() & 0x3f);   // small values: no NaN floats
    b->clean();
    f.in.push_back(b);
  }
  for (size_t i = 0; i < g.numOutputs(); ++i) f.out.push_back(bpurt::Buffer::create(g.output(i).buffer_size));
  return f;
}

bpurt::LaunchArgs argsFor(const Frame& f) {
  bpurt::LaunchArgs a;
  for (size_t i = 0; i < f.in.size(); ++i) a.inputs.push_back({i, f.in[i], 0});
  for (size_t i = 0; i < f.out.size(); ++i) a.outputs.push_back({i, f.out[i], 0});
  return a;
}

// The elements of a tensor, packed: rows padded to a stride carry bytes the BPU leaves
// undefined (it may write anything there), so only the elements are compared.
std::vector<uint8_t> valid(const uint8_t* base, const bpurt::TensorInfo& t) {
  const size_t rank = t.dims.size();
  const size_t elem = bpurt::dtypeSize(t.dtype);
  if (rank == 0) return std::vector<uint8_t>(base, base + t.byte_size);
  const size_t row = (size_t)t.dims[rank - 1] * elem;
  const bool packedRows = t.strides[rank - 1] == (int64_t)elem;
  std::vector<uint8_t> out;
  std::vector<int64_t> idx(rank, 0);
  for (;;) {
    int64_t off = 0;
    for (size_t d = 0; d + 1 < rank; ++d) off += idx[d] * t.strides[d];
    if (packedRows) {
      out.insert(out.end(), base + off, base + off + row);
    } else {
      for (int64_t k = 0; k < t.dims[rank - 1]; ++k) {
        const uint8_t* p = base + off + k * t.strides[rank - 1];
        out.insert(out.end(), p, p + elem);
      }
    }
    size_t d = rank - 1;
    while (d > 0) {
      if (++idx[d - 1] < t.dims[d - 1]) break;
      idx[d - 1] = 0;
      --d;
    }
    if (d == 0) return out;
  }
}

// Outputs of a synchronous run on the frame's inputs, into fresh buffers.
std::vector<std::vector<uint8_t>> reference(bpurt::Graph& g, const Frame& f) {
  Frame r = f;
  r.out.clear();
  for (size_t i = 0; i < g.numOutputs(); ++i) r.out.push_back(bpurt::Buffer::create(g.output(i).buffer_size));
  for (size_t i = 0; i < f.in.size(); ++i) g.bindInput(i, f.in[i]);
  for (size_t i = 0; i < r.out.size(); ++i) g.bindOutput(i, r.out[i]);
  g.run();
  std::vector<std::vector<uint8_t>> v;
  for (size_t i = 0; i < r.out.size(); ++i)
    v.push_back(valid(static_cast<const uint8_t*>(r.out[i]->data()) + g.output(i).offset, g.output(i)));
  return v;
}

bool verbose = false;

bool same(bpurt::Graph& g, const Frame& f, const std::vector<std::vector<uint8_t>>& ref) {
  bool ok = true;
  for (size_t i = 0; i < f.out.size(); ++i) {
    const auto v = valid(static_cast<const uint8_t*>(f.out[i]->data()) + g.output(i).offset, g.output(i));
    if (v == ref[i]) continue;
    ok = false;
    if (verbose) {
      size_t n = 0, first = SIZE_MAX;
      for (size_t k = 0; k < ref[i].size(); ++k)
        if (v[k] != ref[i][k]) ++n, first = std::min(first, k);
      std::printf("        output %zu (%s): %zu of %zu element bytes differ, first at %zu\n", i, g.output(i).name.c_str(), n,
                  ref[i].size(), first);
    }
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: bpurt_stream_test <model.hbm> [graph] [--frames N]\n");
    return 2;
  }
  std::string path = argv[1], graph;
  int frames = 8;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--frames" && i + 1 < argc) frames = std::atoi(argv[++i]);
    else if (a == "-v") verbose = true;
    else graph = a;
  }
  try {
    auto model = bpurt::Model::open(path);
    if (graph.empty()) graph = model->graphNames().at(0);
    const auto dev = bpurt::device();
    std::printf("board: %s, %u BPU core(s); %s graph %s\n", dev.board.c_str(), dev.cores, path.c_str(), graph.c_str());

    // Two graphs of the same file on their own scratches, so two streams can overlap.
    bpurt::GraphOptions o1, o2;
    o1.scratch = bpurt::Scratch::create();
    o2.scratch = bpurt::Scratch::create();
    const bool oneCore = model->info(graph).cores == 1;
    if (dev.cores > 1 && oneCore) o2.core = 1;   // the second stream's graph on another core
    bpurt::Graph g1(model, graph, o1), g2(model, graph, o2), gref(model, graph);
    std::mt19937 rng(1234);

    std::vector<Frame> fs;
    std::vector<std::vector<std::vector<uint8_t>>> refs;
    for (int k = 0; k < frames; ++k) {
      fs.push_back(makeFrame(g1, rng));
      refs.push_back(reference(gref, fs.back()));
    }
    {   // the graph itself: the same inputs give the same outputs, on either scratch
      bool det = true;
      for (int k = 0; k < frames && k < 3; ++k) {
        auto again = reference(gref, fs[k]);
        auto other = reference(g1, fs[k]);
        for (size_t i = 0; i < again.size(); ++i) {
          if (again[i] != refs[k][i]) det = false, std::printf("        frame %d output %zu: run() twice differs\n", k, i);
          if (other[i] != refs[k][i]) det = false, std::printf("        frame %d output %zu: another scratch differs\n", k, i);
        }
      }
      check(det, "run() is repeatable, on the model's scratch and on another");
    }

    // 1. One stream, every frame on its own buffers, host functions in order.
    {
      bpurt::Stream s(bpurt::StreamOptions{-1, "one"});
      std::vector<int> order;
      const auto self = std::this_thread::get_id();
      bool offThread = true;
      for (int k = 0; k < frames; ++k) {
        s.launch(g1, argsFor(fs[k]));
        s.host([&, k] {
          order.push_back(k);
          offThread = offThread && std::this_thread::get_id() != self;
        });
      }
      s.synchronize();
      bool ok = true;
      for (int k = 0; k < frames; ++k) ok = ok && same(g1, fs[k], refs[k]);
      check(ok, "one stream: " + std::to_string(frames) + " launches, outputs equal run()'s");
      bool inOrder = (int)order.size() == frames;
      for (int k = 0; inOrder && k < frames; ++k) inOrder = order[k] == k;
      check(inOrder && offThread, "host functions ran in order, on the stream's thread");
    }

    // 2. Two streams, alternating frames, timed against one stream.
    for (auto& f : fs)
      for (auto& b : f.out) std::memset(b->data(), 0, b->size()), b->clean();
    {
      bpurt::Stream a(bpurt::StreamOptions{-1, "a"}), b(bpurt::StreamOptions{-1, "b"});
      bpurt::Event t0, t1;
      a.record(t0);
      for (int k = 0; k < frames; ++k) (k % 2 ? b : a).launch(k % 2 ? g2 : g1, argsFor(fs[k]));
      bpurt::Event aDone, bDone;
      a.record(aDone);
      b.record(bDone);
      a.wait(bDone);
      a.record(t1);
      a.synchronize();
      check(bDone.query() && aDone.query(), "the event of stream b held stream a until b was done");
      bool ok = true;
      for (int k = 0; k < frames; ++k) ok = ok && same(k % 2 ? g2 : g1, fs[k], refs[k]);
      check(ok, "two streams: outputs equal run()'s");
      const double two = bpurt::Event::elapsedMs(t0, t1);

      bpurt::Event u0, u1;
      a.record(u0);
      for (int k = 0; k < frames; ++k) a.launch(g1, argsFor(fs[k]));
      a.record(u1);
      a.synchronize();
      const double one = bpurt::Event::elapsedMs(u0, u1);
      std::printf("        %d frames: one stream %.2f ms, two streams %.2f ms\n", frames, one, two);
    }

    // 2b. Every core of the board, one graph and one stream per core.
    if (dev.cores > 1 && oneCore) {
      std::vector<std::unique_ptr<bpurt::Graph>> gs;
      std::vector<std::unique_ptr<bpurt::Stream>> ss;
      for (uint32_t c = 0; c < dev.cores; ++c) {
        bpurt::GraphOptions o;
        o.scratch = bpurt::Scratch::create();
        o.core = c;
        gs.push_back(std::make_unique<bpurt::Graph>(model, graph, o));
        ss.push_back(std::make_unique<bpurt::Stream>(bpurt::StreamOptions{-1, "core" + std::to_string(c)}));
      }
      std::vector<Frame> outs;
      for (int k = 0; k < frames; ++k) {
        Frame f = fs[k];
        f.out.clear();
        for (size_t i = 0; i < gs[0]->numOutputs(); ++i) f.out.push_back(bpurt::Buffer::create(gs[0]->output(i).buffer_size));
        outs.push_back(f);
      }
      bpurt::Event t0, t1;
      ss[0]->record(t0);
      for (uint32_t c = 1; c < dev.cores; ++c) ss[c]->wait(t0);
      for (int k = 0; k < frames; ++k) ss[k % dev.cores]->launch(*gs[k % dev.cores], argsFor(outs[k]));
      std::vector<bpurt::Event> done(dev.cores);
      for (uint32_t c = 1; c < dev.cores; ++c) {
        ss[c]->record(done[c]);
        ss[0]->wait(done[c]);
      }
      ss[0]->record(t1);
      for (auto& s : ss) s->synchronize();
      bool ok = true;
      for (int k = 0; k < frames; ++k) ok = ok && same(*gs[k % dev.cores], outs[k], refs[k]);
      check(ok, std::to_string(dev.cores) + " cores, one graph and stream each: outputs equal run()'s");
      std::printf("        %d frames on %u cores: %.2f ms\n", frames, dev.cores, bpurt::Event::elapsedMs(t0, t1));
    }

    // 3. A failure is sticky, travels through events, and is reported once.
    {
      bpurt::Stream a(bpurt::StreamOptions{-1, "fail"}), b(bpurt::StreamOptions{-1, "follow"});
      bpurt::Event e;
      bool ranAfter = false;
      a.host([] { throw bpurt::Error("deliberate"); });
      a.host([&] { ranAfter = true; });
      a.launch(g1, argsFor(fs[0]));
      a.record(e);
      b.wait(e);
      bool caught = false, again = false, bCaught = false, evFailed = false;
      try {
        a.synchronize();
      } catch (const bpurt::Error& x) {
        caught = std::string(x.what()) == "deliberate";
      }
      try {
        e.synchronize();
      } catch (const bpurt::Error&) {
        evFailed = true;
      }
      try {
        b.synchronize();
      } catch (const bpurt::Error&) {
        bCaught = true;
      }
      try {
        a.launch(g1, argsFor(fs[1]));
        a.synchronize();
        again = same(g1, fs[1], refs[1]);
      } catch (...) {
      }
      check(caught && !ranAfter, "a failure skips later work and synchronize() rethrows it");
      check(evFailed && e.failed(), "an event recorded after a failure is marked failed");
      check(bCaught, "a stream waiting on that event fails too");
      check(again, "after the failure was reported, the stream runs again");
    }

    // 4. Destroying a stream finishes its work.
    {
      bool done = false;
      {
        bpurt::Stream s;
        s.launch(g1, argsFor(fs[0]));
        s.host([&] { done = true; });
      }
      check(done, "a stream's destructor finishes the queued work");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bpurt_stream_test: %s\n", e.what());
    return 1;
  }
  std::printf(failures ? "=== %d check(s) failed\n" : "=== all checks passed\n", failures);
  return failures ? 1 : 0;
}
