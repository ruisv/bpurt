// The libbpu calls this module makes, and a registry of everything it holds.
//
// libbpu is the vendor's user-space driver library (public header hb_bpu.h). Memory from
// it is mapped for the BPU when allocated; the UCP allocator's memory cannot be used here.
//
// Why a registry: the driver releases a process's BPU mappings when its file descriptors
// close at exit, and in that path it can unmap a buffer twice or use an ION handle that is
// already gone, depending on the order the descriptors close in. Freeing everything
// ourselves first avoids that path. The registry frees whatever is still alive from an
// atexit handler — tasks first, then memory, then the core handles — and objects destroyed
// after that find their resources already released and do nothing.
#pragma once

#include <cstdint>

namespace bpurt {
namespace detail {

// The most BPU cores a board has (the S600: 4).
constexpr uint32_t kMaxCores = 4;

struct DevMem {
  uint64_t va = 0;     // CPU address (libbpu's bpu_addr_t; for registered memory the owner's)
  uint64_t size = 0;
  uint64_t dev = 0;    // device-side IOVA (what BPU instructions and registers use), core 0
  uint64_t host = 0;   // host-side IOVA (what the BPU's task manager uses), core 0
  uint64_t bpuVa = 0;  // the address the descriptors carry (the one libbpu knows): `va`
  uint64_t mapBase = 0, mapSize = 0;   // external memory: libbpu's mapping of it, else 0
  bool sram = false;   // on-chip L2 memory from devAllocL2m: devFree also gives it back
  // dev / host per core. On a board with several cores every allocation is mapped for each
  // of them, under addresses that may differ from core to core (BPU_SHARED makes the
  // device side the same; the host side can still differ).
  uint64_t coreDev[kMaxCores] = {0, 0, 0, 0};
  uint64_t coreHost[kMaxCores] = {0, 0, 0, 0};
};

constexpr uint32_t kMemCacheable = 1;      // BPU_CACHEABLE
constexpr uint32_t kMemShared = 0x200;     // BPU_SHARED: one device IOVA on every core

// Allocate and, unless `zero` is false, zero-fill and clean. Throws Error on failure.
DevMem devAlloc(uint64_t size, uint32_t flags, const char* label, bool zero = true);
void devFree(DevMem& m);   // no-op on an empty or already released allocation
// Memory from the hb_mem allocators (UCP, codecs, camera) made visible to the BPU by its CPU
// address, the way the vendor runtime does it: libbpu asks ION what the buffer is and maps
// all of it — scattered pages included — for the core. devFree unmaps; several mappings of
// one buffer coexist. Throws Error for memory libbpu does not recognise (plain malloc).
DevMem devMapExternal(uint64_t va, uint64_t size);
// The BPU's on-chip L2 memory (L2M; the S600 has 24 MiB): `size` bytes of it, taken the way
// the vendor runtime takes it — from the SRAM heap of hb_mem, the vendor's memory library
// under libbpu — and mapped for every core like external memory. Neither zeroed nor
// cleaned: the CPU never touches it. Throws Error when the heap cannot give that much
// (another process may hold it) or the board has none.
DevMem devAllocL2m(uint64_t size, const char* label);
void devClean(uint64_t va, uint64_t size);
void devInvalidate(uint64_t va, uint64_t size);
uint64_t devIovaOf(uint64_t va, uint32_t core = 0);   // libbpu's own lookup, used to cross-check
uint64_t hostIovaOf(uint64_t va, uint32_t core = 0);

// The handle tasks for `core` are submitted through: one per core, each covering that core
// only (as the vendor runtime opens them). Opened on first use.
uint64_t coreHandle(uint32_t core = 0);
uint32_t coreCount();       // BPU cores on this board
int32_t corePhysical(uint32_t core);   // the hardware index behind a core index (< 0: none)

// libbpu tasks. A task is configured once and then submitted any number of times.
uint64_t taskAlloc();
// The same without throwing: 0 when the driver refused (its code in *code), e.g. when every
// task id on the board is taken.
uint64_t taskTryAlloc(int* code = nullptr);
void taskFree(uint64_t task);    // cancels it first if it may still be queued
void taskConfigure(uint64_t task, uint64_t descVa, uint32_t descSize);
void taskSetPriority(uint64_t task, uint32_t prio);
int taskSubmit(uint64_t task, uint32_t core = 0);   // 0 or a libbpu error code
int taskWait(uint64_t task, int timeoutMs);
void taskCancel(uint64_t task);

// The tasks of a node compiled for several cores run at the same time, one per core, and
// wait for each other inside the BPU; each is bound to its core once, before it first runs.
void taskBindCore(uint64_t task, uint32_t core);
// Held while those tasks are handed to their cores, so that no other process's multi-core
// tasks get queued in between on some of the cores (each would then wait for the other).
// Threads of this process take turns: the libbpu lock belongs to the process.
class CoreLock {
 public:
  explicit CoreLock(uint32_t mask);
  ~CoreLock();
  CoreLock(const CoreLock&) = delete;
  CoreLock& operator=(const CoreLock&) = delete;

 private:
  uint64_t lock_ = 0;
};

uint64_t liveBytes();      // memory currently allocated through devAlloc
uint64_t liveTasks();

// Test hooks for the error paths: the n-th devAlloc / taskAlloc from now on (1: the next
// one) fails the way an exhausted driver would make it fail, without asking the driver;
// 0 disarms. devAllocL2m counts as a devAlloc. Running the board out of memory for real is not an option: when the kernel's
// scatter-gather ION allocator fails with nothing left, it has been seen to oops.
void failMemAllocation(uint32_t n);
void failTaskAllocation(uint32_t n, uint32_t count = 1);   // `count` allocations in a row from the n-th
bool released();           // shutdown() has run
void releaseAll();         // shutdown()

}  // namespace detail
}  // namespace bpurt
