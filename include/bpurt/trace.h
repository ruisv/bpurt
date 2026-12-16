// bpurt trace — a timeline of what ran where, in the Chrome trace event format: open the
// file in Perfetto (ui.perfetto.dev) or chrome://tracing.
//
// Set BPURT_TRACE=<file.json> to trace a whole process (the file is written at exit), or call
// traceStart() / traceStop() around the part of interest. Recorded:
//   * every graph run, on the thread that finished it, from submit() to the end of wait();
//   * every BPU node, from its submission to its completion, on a track per BPU core (a node
//     compiled for several cores shows on each of them);
//   * every run of CPU nodes between BPU segments, on the thread that ran it, named by its
//     operators;
//   * stream host functions and the time a stream spent waiting for an event.
// BPU times are what the host saw: queueing behind other work on the core is included.
// Recording stops after BPURT_TRACE_MAX events (default 2,000,000), noted in the file.
#pragma once

#include <string>

namespace bpurt {

/// Start recording; a trace already in progress is written first.
void traceStart(const std::string& path);
/// Write the file and stop recording. Does nothing when not recording. Throws Error if the
/// file cannot be written.
void traceStop();
bool tracing();

}  // namespace bpurt
