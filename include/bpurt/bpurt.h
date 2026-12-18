// bpurt — runs compiled BPU graphs (.hbm) on D-Robotics RDK S100 / S100P / S600 boards
// through libbpu, the board's user-space driver library, alone.
//
//   runtime.h  models, graphs, buffers: load a file, bind memory, run
//   stream.h   streams and events: ordered asynchronous work for the BPU and the CPU
//   status.h   BPU memory and load, read from /proc and sysfs (what bputop shows)
//   trace.h    a timeline of graph runs, BPU nodes and CPU nodes (BPURT_TRACE=file.json)
//   ops.h      int8 matrix multiply on the BPU's tensor engine, exact int32 sums (a small BLAS)
#pragma once

#include "bpurt/runtime.h"
#include "bpurt/status.h"
#include "bpurt/stream.h"
#include "bpurt/trace.h"
#include "bpurt/ops.h"
