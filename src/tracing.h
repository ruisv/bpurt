// The recording side of include/bpurt/trace.h, for the runtime.
#pragma once

#include <atomic>
#include <chrono>
#include <string>

namespace bpurt {
namespace detail {

extern std::atomic<bool> gTracing;
inline bool traceOn() { return gTracing.load(std::memory_order_relaxed); }

using TraceClock = std::chrono::steady_clock;

// One span on the calling thread. `args` is the inside of a JSON object ("" for none), its
// strings already escaped (traceEscape).
void traceSpan(const char* cat, const std::string& name, TraceClock::time_point start, TraceClock::time_point end,
               const std::string& args = "");
// One span on the track of BPU core `core`.
void traceBpu(uint32_t core, const std::string& name, TraceClock::time_point start, TraceClock::time_point end,
              const std::string& args = "");
std::string traceEscape(const std::string& s);

}  // namespace detail
}  // namespace bpurt
