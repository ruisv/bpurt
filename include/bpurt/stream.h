// bpurt streams and events — ordered, asynchronous work for the BPU and the CPU, in the
// manner of CUDA streams.
//
// A Stream is a queue the host fills and a thread of the stream's own empties, in order:
// graph launches, CPU functions, event records and waits. The host returns from each call
// at once, so it can prepare the next frame while the BPU runs this one. Work on different
// streams runs concurrently: each stream keeps one graph run in flight, and the driver
// queues the BPU tasks of all of them (on a board with several cores, on whichever core is
// free). Events order work across streams and time it.
//
//   bpurt::Stream s;
//   bpurt::Event done;
//   bpurt::LaunchArgs a;
//   a.inputs = {{0, frame}};                             // frame: a Buffer the CPU just filled
//   a.run.clean_inputs = true;
//   s.launch(detect, a);                                 // runs once earlier work is done
//   s.host([&] { decodeBoxes(detect.outputData(0)); });  // then this, on the stream's thread
//   s.record(done);
//   ...                                                  // the host carries on meanwhile
//   s.synchronize();                                     // waits; rethrows a failure
//
// Rules:
//   * A graph launched on a stream belongs to that stream until the launch has finished: do
//     not call anything on it, nor launch it on another stream, before then (wait for an
//     event recorded after the launch, or synchronize the stream). The Graph itself must
//     outlive its launches; buffers passed in LaunchArgs are kept alive by the stream.
//   * Graphs sharing a Scratch (by default, the graphs of one model) take turns even on
//     different streams; give them separate Scratches to run them at the same time. Graphs
//     that use the S600's on-chip L2 memory (max_l2m_size builds) take turns with each other
//     whatever their Scratch: a process has one L2M.
//   * Write an input, then clean() it (or set RunOptions::clean_inputs), before the launch
//     that reads it runs. Outputs are invalidated as RunOptions says.
//   * Failures are sticky: once a launch or a host function throws, the stream skips its
//     later launches and host functions, marks events it records as failed, and
//     synchronize() rethrows the first failure — after which the stream is usable again.
//     A stream that waits on a failed event fails too.
#pragma once

#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "bpurt/runtime.h"

namespace bpurt {

/// A point in a stream's work. Record it on a stream; it completes when the stream gets
/// there. An Event that was never recorded counts as complete. Copies share one event.
class Event {
 public:
  Event();
  /// Has the stream reached the last record() of this event?
  bool query() const;
  /// Block until it has. Throws Error if the work before it failed.
  void synchronize() const;
  /// Did the work before it fail? (false until it completes)
  bool failed() const;
  /// Milliseconds between two completed events, by the host clock when each was reached.
  static double elapsedMs(const Event& start, const Event& end);

  struct State;

 private:
  friend class Stream;
  std::shared_ptr<State> s_;
};

/// One buffer for one input or output of a launch (Graph::bindInput / bindOutput).
struct Binding {
  size_t index = 0;
  std::shared_ptr<Buffer> buffer;
  uint64_t offset = 0;
};

/// What a launch changes on the graph before it runs, applied on the stream's thread in
/// order, so consecutive launches of one graph can each use their own buffers.
struct LaunchArgs {
  std::vector<Binding> inputs, outputs;
  /// Image inputs: strides to run with (Graph::setInputStrides), by input index.
  std::vector<std::pair<size_t, std::vector<int64_t>>> strides;
  RunOptions run;   ///< e.g. run.clean_inputs for inputs the CPU just wrote
};

struct StreamOptions {
  /// The libbpu priority every graph launched here runs with (Graph::setPriority); -1 keeps
  /// each graph's own.
  int priority = -1;
  std::string name;   ///< for messages
};

class Stream {
 public:
  explicit Stream(StreamOptions options = {});
  /// Finishes the queued work first; a failure nobody collected is dropped.
  ~Stream();
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;

  /// Run `graph` after the work queued before, with `args` applied first.
  void launch(Graph& graph, LaunchArgs args = {});
  /// Run `fn` on the stream's thread after the work queued before. What it throws fails the
  /// stream. It may queue more work on this or another stream, but must not wait for this one.
  void host(std::function<void()> fn);
  /// Mark this point: `event` completes once the work queued before it is done.
  void record(Event& event);
  /// Hold the work queued after this until `event` (as last recorded, on any stream) is
  /// complete. Not recorded yet: no wait.
  void wait(const Event& event);

  /// Block until everything queued is done; rethrow the first failure since the last call.
  void synchronize();
  /// Is everything queued done?
  bool query() const;
  const std::string& name() const;

  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
};

/// What this board runs.
struct DeviceInfo {
  std::string board;                 ///< model name from the device tree, e.g. "... RDK S100P ..."
  uint32_t cores = 0;                ///< BPU cores
  std::vector<std::string> marches;  ///< code bpurt runs here, e.g. {"nash-m", "nash-e"}
};
DeviceInfo device();

}  // namespace bpurt
