// Tracing (include/bpurt/trace.h, src/tracing.h).
#include "bpurt/trace.h"

#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <vector>

#include "bpurt/runtime.h"
#include "tracing.h"

namespace bpurt {
namespace detail {

std::atomic<bool> gTracing{false};

namespace {

constexpr int kBpuTrack = 1 << 30;   // + core: tids no thread has

struct Span {
  const char* cat;
  std::string name, args;
  int tid;
  TraceClock::time_point start, end;
};

struct Tracer {
  std::mutex mu;
  std::string path;
  TraceClock::time_point origin;
  std::vector<Span> spans;
  std::map<int, std::string> threads;   // tid -> name
  size_t max = 2000000;
  bool full = false;

  void add(Span s) {
    std::lock_guard<std::mutex> l(mu);
    if (!gTracing.load(std::memory_order_relaxed)) return;
    if (spans.size() >= max) {
      full = true;
      return;
    }
    if (s.tid < kBpuTrack && !threads.count(s.tid)) {
      char name[32] = {0};
      pthread_getname_np(pthread_self(), name, sizeof name);
      threads[s.tid] = name;
    }
    spans.push_back(std::move(s));
  }

  // Write and clear; call with `mu` held.
  void write() {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw Error("trace: cannot write " + path);
    const int pid = (int)getpid();
    auto us = [&](TraceClock::time_point t) { return std::chrono::duration<double, std::micro>(t - origin).count(); };
    std::fprintf(f, "{\"displayTimeUnit\":\"ms\",\"traceEvents\":[\n");
    std::fprintf(f, "{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":%d,\"args\":{\"name\":\"bpurt\"}}", pid);
    std::map<int, bool> cores;
    for (const auto& s : spans)
      if (s.tid >= kBpuTrack) cores[s.tid] = true;
    for (const auto& c : cores)
      std::fprintf(f, ",\n{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":%d,\"tid\":%d,\"args\":{\"name\":\"BPU core %d\"}}", pid,
                   c.first, c.first - kBpuTrack);
    for (const auto& t : threads)
      std::fprintf(f, ",\n{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":%d,\"tid\":%d,\"args\":{\"name\":\"%s\"}}", pid, t.first,
                   traceEscape(t.second.empty() ? "thread " + std::to_string(t.first) : t.second).c_str());
    for (const auto& s : spans)
      std::fprintf(f, ",\n{\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"X\",\"pid\":%d,\"tid\":%d,\"ts\":%.3f,\"dur\":%.3f,\"args\":{%s}}",
                   traceEscape(s.name).c_str(), s.cat, pid, s.tid, us(s.start), us(s.end) - us(s.start), s.args.c_str());
    if (full)
      std::fprintf(f, ",\n{\"name\":\"trace full: recording stopped (BPURT_TRACE_MAX)\",\"ph\":\"i\",\"s\":\"g\",\"pid\":%d,\"tid\":0,\"ts\":%.3f}",
                   pid, us(spans.back().end));
    std::fprintf(f, "\n]}\n");
    const bool bad = std::ferror(f) != 0;
    if (std::fclose(f) != 0 || bad) throw Error("trace: writing " + path + " failed");
    spans.clear();
    threads.clear();
    full = false;
  }
};

Tracer& tracer() {
  static Tracer* t = new Tracer;   // never destroyed: the exit handler may run after statics are gone
  return *t;
}

int threadId() {
  thread_local int id = (int)syscall(SYS_gettid);
  return id;
}

void writeAtExit() {
  try {
    traceStop();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bpurt: %s\n", e.what());
  }
}

// BPURT_TRACE=<file>: trace the whole process.
struct FromEnvironment {
  FromEnvironment() {
    const char* p = std::getenv("BPURT_TRACE");
    if (!p || !*p) return;
    traceStart(p);
    std::atexit(writeAtExit);
  }
} fromEnvironment;

}  // namespace

std::string traceEscape(const std::string& s) {
  std::string o;
  o.reserve(s.size());
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') {
      o += '\\';
      o += (char)c;
    } else if (c < 0x20) {
      char b[8];
      std::snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else {
      o += (char)c;
    }
  }
  return o;
}

void traceSpan(const char* cat, const std::string& name, TraceClock::time_point start, TraceClock::time_point end,
               const std::string& args) {
  tracer().add(Span{cat, name, args, threadId(), start, end});
}

void traceBpu(uint32_t core, const std::string& name, TraceClock::time_point start, TraceClock::time_point end,
              const std::string& args) {
  tracer().add(Span{"bpu", name, args, kBpuTrack + (int)core, start, end});
}

}  // namespace detail

void traceStart(const std::string& path) {
  using namespace detail;
  Tracer& t = tracer();
  std::lock_guard<std::mutex> l(t.mu);
  if (gTracing.load()) t.write();
  t.path = path;
  t.origin = TraceClock::now();
  if (const char* m = std::getenv("BPURT_TRACE_MAX")) {
    const long v = std::atol(m);
    if (v > 0) t.max = (size_t)v;
  }
  gTracing.store(true);
}

void traceStop() {
  using namespace detail;
  Tracer& t = tracer();
  std::lock_guard<std::mutex> l(t.mu);
  if (!gTracing.load()) return;
  gTracing.store(false);
  t.write();
}

bool tracing() { return detail::gTracing.load(); }

}  // namespace bpurt
