// Streams and events (include/bpurt/stream.h).
#include "bpurt/stream.h"

#include <pthread.h>

#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

#include "bpu.h"
#include "bpurt/status.h"
#include "tracing.h"

namespace bpurt {

namespace {
using Clock = std::chrono::steady_clock;
}  // namespace

// ── Event ──────────────────────────────────────────────────────────────────────────────
// Generations: record() takes the next one; the stream marks it reached when it gets there.
// Waiting for "the event" means waiting for the generation recorded last at the time.
struct Event::State {
  std::mutex mu;
  std::condition_variable cv;
  uint64_t recorded = 0;
  uint64_t reached = 0;
  bool failed = false;   // the work before the reached generation failed
  Clock::time_point at{};

  void reach(uint64_t gen, bool fail) {
    {
      std::lock_guard<std::mutex> l(mu);
      if (gen > reached) {
        reached = gen;
        failed = fail;
        at = Clock::now();
      }
    }
    cv.notify_all();
  }
  // Wait for generation `gen`; true if the work before it failed.
  bool await(uint64_t gen) {
    std::unique_lock<std::mutex> l(mu);
    cv.wait(l, [&] { return reached >= gen; });
    return failed;
  }
};

Event::Event() : s_(std::make_shared<State>()) {}

bool Event::query() const {
  std::lock_guard<std::mutex> l(s_->mu);
  return s_->reached >= s_->recorded;
}

void Event::synchronize() const {
  uint64_t gen;
  {
    std::lock_guard<std::mutex> l(s_->mu);
    gen = s_->recorded;
  }
  if (s_->await(gen)) throw Error("event: the work before it failed");
}

bool Event::failed() const {
  std::lock_guard<std::mutex> l(s_->mu);
  return s_->reached >= s_->recorded && s_->reached > 0 && s_->failed;
}

double Event::elapsedMs(const Event& start, const Event& end) {
  Clock::time_point a, b;
  for (const Event* e : {&start, &end}) {
    std::lock_guard<std::mutex> l(e->s_->mu);
    if (e->s_->recorded == 0 || e->s_->reached < e->s_->recorded)
      throw Error("Event::elapsedMs: an event that was not recorded, or not reached yet");
    (e == &start ? a : b) = e->s_->at;
  }
  return std::chrono::duration<double, std::milli>(b - a).count();
}

// ── Stream ─────────────────────────────────────────────────────────────────────────────
namespace {

struct Item {
  enum Kind { kLaunch, kHost, kRecord, kWait } kind = kHost;
  Graph* graph = nullptr;
  LaunchArgs args;
  std::function<void()> fn;
  std::shared_ptr<Event::State> event;
  uint64_t gen = 0;
};

}  // namespace

struct Stream::Impl {
  StreamOptions opt;
  mutable std::mutex mu;
  std::condition_variable work;   // an item was queued, or stop
  std::condition_variable idle;   // the queue drained
  std::deque<Item> queue;
  bool busy = false;              // the worker is running an item
  bool stop = false;
  std::exception_ptr error;       // the first failure since synchronize() last reported one
  std::thread worker;

  void push(Item it) {
    {
      std::lock_guard<std::mutex> l(mu);
      queue.push_back(std::move(it));
    }
    work.notify_one();
  }

  void run(Item& it, bool failed) {
    switch (it.kind) {
      case Item::kLaunch: {
        if (failed) return;
        Graph& g = *it.graph;
        for (const Binding& b : it.args.inputs) g.bindInput(b.index, b.buffer, b.offset);
        for (const Binding& b : it.args.outputs) g.bindOutput(b.index, b.buffer, b.offset);
        for (const auto& s : it.args.strides) g.setInputStrides(s.first, s.second);
        if (opt.priority >= 0) g.setPriority((uint32_t)opt.priority);
        g.run(it.args.run);
        return;
      }
      case Item::kHost: {
        if (failed) return;
        const auto t = Clock::now();
        it.fn();
        if (detail::traceOn()) detail::traceSpan("stream", "host function", t, Clock::now(), "\"stream\":\"" + detail::traceEscape(opt.name) + "\"");
        return;
      }
      case Item::kRecord:
        it.event->reach(it.gen, failed);
        return;
      case Item::kWait: {
        if (failed) return;
        const auto t = Clock::now();
        const bool bad = it.event->await(it.gen);
        if (detail::traceOn()) detail::traceSpan("stream", "wait for event", t, Clock::now(), "\"stream\":\"" + detail::traceEscape(opt.name) + "\"");
        if (bad) throw Error("stream " + opt.name + ": an event it waited for marks failed work");
        return;
      }
    }
  }

  void loop() {
    for (;;) {
      Item it;
      bool failed;
      {
        std::unique_lock<std::mutex> l(mu);
        work.wait(l, [&] { return stop || !queue.empty(); });
        if (queue.empty()) return;   // stopping, and nothing left
        it = std::move(queue.front());
        queue.pop_front();
        busy = true;
        failed = error != nullptr;
      }
      std::exception_ptr e;
      try {
        run(it, failed);
      } catch (...) {
        e = std::current_exception();
      }
      it = Item{};   // let go of buffers and functions before reporting the item done
      {
        std::lock_guard<std::mutex> l(mu);
        if (e && !error) error = e;
        busy = false;
        if (queue.empty()) idle.notify_all();
      }
    }
  }
};

Stream::Stream(StreamOptions options) : impl_(new Impl) {
  impl_->opt = std::move(options);
  if (impl_->opt.name.empty()) impl_->opt.name = "stream";
  impl_->worker = std::thread([d = impl_.get()] { d->loop(); });
  const std::string thread = ("bpurt:" + impl_->opt.name).substr(0, 15);
  pthread_setname_np(impl_->worker.native_handle(), thread.c_str());
}

Stream::~Stream() {
  {
    std::lock_guard<std::mutex> l(impl_->mu);
    impl_->stop = true;
  }
  impl_->work.notify_one();
  if (impl_->worker.joinable()) {
    if (impl_->worker.get_id() == std::this_thread::get_id()) impl_->worker.detach();   // destroyed by its own host function
    else impl_->worker.join();
  }
}

void Stream::launch(Graph& graph, LaunchArgs args) {
  Item it;
  it.kind = Item::kLaunch;
  it.graph = &graph;
  it.args = std::move(args);
  impl_->push(std::move(it));
}

void Stream::host(std::function<void()> fn) {
  if (!fn) throw Error("Stream::host: no function");
  Item it;
  it.kind = Item::kHost;
  it.fn = std::move(fn);
  impl_->push(std::move(it));
}

void Stream::record(Event& event) {
  Item it;
  it.kind = Item::kRecord;
  it.event = event.s_;
  {
    std::lock_guard<std::mutex> l(event.s_->mu);
    it.gen = ++event.s_->recorded;
  }
  impl_->push(std::move(it));
}

void Stream::wait(const Event& event) {
  Item it;
  it.kind = Item::kWait;
  it.event = event.s_;
  {
    std::lock_guard<std::mutex> l(event.s_->mu);
    it.gen = event.s_->recorded;
  }
  if (it.gen == 0) return;   // never recorded: nothing to wait for
  impl_->push(std::move(it));
}

void Stream::synchronize() {
  if (impl_->worker.get_id() == std::this_thread::get_id())
    throw Error("stream " + impl_->opt.name + ": synchronize() from its own host function would wait forever");
  std::exception_ptr e;
  {
    std::unique_lock<std::mutex> l(impl_->mu);
    impl_->idle.wait(l, [&] { return impl_->queue.empty() && !impl_->busy; });
    std::swap(e, impl_->error);
  }
  if (e) std::rethrow_exception(e);
}

bool Stream::query() const {
  std::lock_guard<std::mutex> l(impl_->mu);
  return impl_->queue.empty() && !impl_->busy;
}

const std::string& Stream::name() const { return impl_->opt.name; }

// ── Device ─────────────────────────────────────────────────────────────────────────────
DeviceInfo device() {
  DeviceInfo d;
  d.board = bpuStatus().board;
  d.cores = detail::coreCount();
  if (d.cores > 1) d.marches = {"nash-p"};
  else d.marches = {"nash-m", "nash-e"};
  return d;
}

}  // namespace bpurt
