// libbpu wrappers and the resource registry — see bpu.h.
#include "bpu.h"

#include <hb_bpu.h>
#include <hb_bpu_mem.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "bpurt/runtime.h"

namespace bpurt {
namespace detail {

namespace {

struct Registry {
  std::mutex mu;
  std::unordered_map<uint64_t, uint64_t> mem;   // va -> size
  std::vector<std::pair<uint64_t, uint64_t>> maps;   // external memory mapped (base, size)
  std::unordered_set<uint64_t> sram;   // L2M buffers from hb_mem's SRAM heap (CPU address)
  bool hbMemOpen = false;              // this module's own reference to hb_mem, see HbMem
  std::unordered_set<uint64_t> tasks;
  uint64_t bytes = 0;
  bool coreOpen[kMaxCores] = {false, false, false, false};
  hb_bpu_core_t core[kMaxCores]{};
  bool allOpen = false;   // one handle over every core: maps external memory for all of them
  hb_bpu_core_t all{};
  bool atexitSet = false;
  bool released = false;
  uint32_t failMemIn = 0, failTaskIn = 0, failTaskCount = 0;   // test hooks, see bpu.h
};

Registry& reg() {
  static Registry* r = new Registry;   // never destroyed: the atexit handler still needs it
  return *r;
}

void atExit() { releaseAll(); }

// Call with the lock held.
void ensureAtexit(Registry& r) {
  if (!r.atexitSet) {
    std::atexit(atExit);
    r.atexitSet = true;
  }
}

void ensureLive(Registry& r) {
  if (r.released) throw Error("bpurt: used after shutdown()");
}

}  // namespace

DevMem devAlloc(uint64_t size, uint32_t flags, const char* label, bool zero) {
  Registry& r = reg();
  // Rounded to 4 KiB as libbpu maps whole pages; at least one page so nothing is empty.
  uint64_t n = ((size ? size : 1) + 0xfff) & ~uint64_t(0xfff);
  // libbpu refuses a block that is an exact multiple of 4 GiB ("invalid map size 0", seen
  // on the board with libbpu 2.2.15: its check looks at the low 32 bits only). One page
  // more keeps those bits non-zero; 4095 and 4400 MiB were both accepted.
  if ((n & 0xffffffffull) == 0) n += 0x1000;
  bool fail = false;
  {
    std::lock_guard<std::mutex> l(r.mu);
    ensureLive(r);
    ensureAtexit(r);
    fail = r.failMemIn && --r.failMemIn == 0;
  }
  const bpu_addr_t va = fail ? 0 : hb_bpu_mem_alloc_with_label(n, flags, label);
  if (!va) throw Error("BPU memory allocation of " + std::to_string(n) + " bytes failed");
  DevMem m;
  m.va = va;
  m.bpuVa = va;
  m.size = n;
  const uint32_t cores = std::min(coreCount(), kMaxCores);
  for (uint32_t c = 0; c < cores; ++c) {
    m.coreDev[c] = hb_bpu_mem_device_iova(va, c);
    m.coreHost[c] = hb_bpu_mem_host_iova(va, c);
  }
  m.dev = m.coreDev[0];
  m.host = m.coreHost[0];
  // Freed ION comes back with its previous tenant's bytes. Zero it so that nothing this
  // module computes can depend on what ran before.
  if (zero) {
    std::memset(reinterpret_cast<void*>(va), 0, n);
    hb_bpu_mem_cache_flush(va, n, BPU_MEM_CLEAN);
  }
  std::lock_guard<std::mutex> l(r.mu);
  r.mem.emplace(va, n);
  r.bytes += n;
  return m;
}

namespace {
// A handle over all the board's cores (one core: core 0's own handle).
hb_bpu_core_t allCores() {
  const uint32_t cores = std::min(coreCount(), kMaxCores);
  if (cores <= 1) return hb_bpu_core_t{coreHandle(0)};
  Registry& r = reg();
  std::lock_guard<std::mutex> l(r.mu);
  ensureLive(r);
  if (!r.allOpen) {
    ensureAtexit(r);
    const int rc = hb_bpu_core_open(&r.all, (1u << cores) - 1, CHOOSE_BY_CAP);
    if (rc != BPU_OK) throw Error("hb_bpu_core_open of all cores failed: " + std::to_string(rc));
    r.allOpen = true;
  }
  return r.all;
}
}  // namespace

DevMem devMapExternal(uint64_t va, uint64_t size) {
  if (!va || !size) throw Error("external memory: no address or no size");
  // Mapped for every core (on a multi-core board through a handle over all of them, as the
  // vendor runtime does): a multi-core graph's tasks use it from each.
  const uint32_t cores = std::min(coreCount(), kMaxCores);
  const hb_bpu_core_t core = allCores();
  Registry& r = reg();
  {
    std::lock_guard<std::mutex> l(r.mu);
    ensureLive(r);
    ensureAtexit(r);
  }
  // libbpu wants a page-aligned start; it maps the whole buffer anyway and reports the IOVAs
  // of the address asked for, so ask from the page and add the rest.
  const uint64_t lead = va & 0xfff;
  hb_bpu_map_t map{};
  hb_bpu_map_iova_info_t info[kMaxCores]{};
  uint32_t n = cores;
  const int rc = hb_bpu_map_iova_info(&map, core, va - lead, size + lead, info, &n);
  bool ok = rc == BPU_OK && n >= cores;
  DevMem m;
  for (uint32_t i = 0; ok && i < n && i < kMaxCores; ++i) {
    const uint32_t c = info[i].core_index;
    ok = c < cores && info[i].device_iova && info[i].host_iova;
    if (ok) {
      m.coreDev[c] = info[i].device_iova + lead;
      m.coreHost[c] = info[i].host_iova + lead;
    }
  }
  for (uint32_t c = 0; ok && c < cores; ++c) ok = m.coreDev[c] && m.coreHost[c];
  if (!ok) {
    if (rc == BPU_OK) hb_bpu_unmap(map);
    throw Error("the BPU driver cannot map " + std::to_string(size) +
                " bytes of external memory (rc " + std::to_string(rc) + "): only memory from the hb_mem allocators can be used");
  }
  m.va = va;
  m.bpuVa = va;
  m.size = size;
  m.dev = m.coreDev[0];
  m.host = m.coreHost[0];
  m.mapBase = map.base;
  m.mapSize = map.size;
  std::lock_guard<std::mutex> l(r.mu);
  r.maps.emplace_back(map.base, map.size);
  return m;
}

namespace {

// hb_mem (libhbmem) is the vendor's memory library; libbpu allocates through it, so it is in
// every process this module runs in. Its SRAM heap is where the vendor runtime takes L2M
// from. Looked up at run time: the library then needs no hb_mem header, and a board without
// the heap never reaches it.
struct HbMemBuf {   // hb_mem_common_buf_t
  int32_t fd = 0, share_id = 0;
  int64_t flags = 0;
  uint64_t size = 0;
  uint8_t* virt_addr = nullptr;
  uint64_t phys_addr = 0, offset = 0;
};
struct HbMem {
  int32_t (*alloc)(uint64_t* sizes, int64_t* flags, uint32_t num, const char* label, bool shared, HbMemBuf* buf) = nullptr;
  int32_t (*free)(uint64_t va) = nullptr;
  // The module is reference-counted (open twice, close once: still open). This module holds a
  // reference of its own while it has SRAM, so that whoever else opened it (libbpu) closing
  // first, at exit, cannot take it away from under the buffers.
  int32_t (*open)() = nullptr;
  int32_t (*close)() = nullptr;
};
const HbMem& hbMem() {
  static const HbMem h = [] {
    HbMem x;
    void* lib = dlopen("libhbmem.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!lib) lib = dlopen("libhbmem.so.1", RTLD_NOW);
    if (lib) {
      x.alloc = reinterpret_cast<decltype(x.alloc)>(dlsym(lib, "hb_mem_scatter_alloc_com_buf_with_label"));
      x.free = reinterpret_cast<decltype(x.free)>(dlsym(lib, "hb_mem_free_buf_with_vaddr"));
      x.open = reinterpret_cast<decltype(x.open)>(dlsym(lib, "hb_mem_module_open"));
      x.close = reinterpret_cast<decltype(x.close)>(dlsym(lib, "hb_mem_module_close"));
    }
    return x;
  }();
  return h;
}

// What the vendor runtime asks hb_mem for when it takes L2M (seen on the S600, system
// software 5.1.0): the SRAM heap, cached, for the BPU, read and written by the CPU.
constexpr int64_t kSramFlags = 0x200000000ll   // HB_MEM_USAGE_PRIV_HEAP_SRAM
                             | 0x4000000ll     // HB_MEM_USAGE_CACHED
                             | 0x2000ll        // HB_MEM_USAGE_HW_BPU
                             | 0x10ll | 0x1ll; // CPU write often, read often

// Hand an SRAM buffer back to hb_mem unless shutdown already did.
void freeSram(uint64_t va) {
  Registry& r = reg();
  {
    std::lock_guard<std::mutex> l(r.mu);
    if (!r.sram.erase(va)) return;
  }
  hbMem().free(va);
}

}  // namespace

DevMem devAllocL2m(uint64_t size, const char* label) {
  const HbMem& h = hbMem();
  if (!h.alloc || !h.free || !h.open || !h.close) throw Error("L2M: hb_mem has no SRAM allocator in this process");
  Registry& r = reg();
  bool fail = false;
  {
    std::lock_guard<std::mutex> l(r.mu);
    ensureLive(r);
    ensureAtexit(r);
    fail = r.failMemIn && --r.failMemIn == 0;   // the test hook counts these with devAlloc's
    if (!fail && !r.hbMemOpen) {
      const int32_t rc = h.open();
      if (rc != 0) throw Error("L2M: hb_mem_module_open failed (" + std::to_string(rc) + ")");
      r.hbMemOpen = true;
    }
  }
  if (fail) throw Error("L2M: allocation refused (test hook)");
  // In whole 64 KiB pages, the board's page size.
  uint64_t n = ((size ? size : 1) + 0xffff) & ~uint64_t(0xffff);
  int64_t flags = kSramFlags;
  HbMemBuf b;
  // One piece, shared: as the vendor runtime allocates it.
  const int32_t rc = h.alloc(&n, &flags, 1, label, true, &b);
  if (rc != 0 || !b.virt_addr)
    throw Error("L2M: " + std::to_string(n) + " bytes of the BPU's L2 memory could not be had (hb_mem error " +
                std::to_string(rc) + "); another process may hold it");
  const uint64_t va = reinterpret_cast<uint64_t>(b.virt_addr);
  {
    std::lock_guard<std::mutex> l(r.mu);
    r.sram.insert(va);
  }
  DevMem m;
  try {
    m = devMapExternal(va, n);
  } catch (...) {
    freeSram(va);
    throw;
  }
  m.sram = true;
  return m;
}

void devFree(DevMem& m) {
  if (m.mapSize) {
    Registry& r = reg();
    bool live = false;
    {
      std::lock_guard<std::mutex> l(r.mu);
      for (auto it = r.maps.begin(); it != r.maps.end(); ++it)
        if (it->first == m.mapBase && it->second == m.mapSize) {   // absent: released by shutdown()
          r.maps.erase(it);
          live = true;
          break;
        }
    }
    if (live) hb_bpu_unmap(hb_bpu_map_t{m.mapBase, m.mapSize});
    if (m.sram) freeSram(m.va);
    m = DevMem{};
    return;
  }
  if (!m.va) return;
  Registry& r = reg();
  {
    std::lock_guard<std::mutex> l(r.mu);
    auto it = r.mem.find(m.va);
    if (it == r.mem.end()) {   // already released by shutdown()
      m = DevMem{};
      return;
    }
    r.bytes -= it->second;
    r.mem.erase(it);
  }
  hb_bpu_mem_free(m.va);
  m = DevMem{};
}

void devClean(uint64_t va, uint64_t size) {
  if (size) hb_bpu_mem_cache_flush(va, size, BPU_MEM_CLEAN);
}
void devInvalidate(uint64_t va, uint64_t size) {
  if (size) hb_bpu_mem_cache_flush(va, size, BPU_MEM_INVALIDATE);
}
uint64_t devIovaOf(uint64_t va, uint32_t core) { return hb_bpu_mem_device_iova(va, core); }
uint64_t hostIovaOf(uint64_t va, uint32_t core) { return hb_bpu_mem_host_iova(va, core); }

uint64_t coreHandle(uint32_t core) {
  if (core >= kMaxCores) throw Error("BPU core " + std::to_string(core) + " out of range");
  Registry& r = reg();
  std::lock_guard<std::mutex> l(r.mu);
  ensureLive(r);
  if (!r.coreOpen[core]) {
    ensureAtexit(r);
    const int rc = hb_bpu_core_open(&r.core[core], 1u << core, CHOOSE_BY_CAP);
    if (rc != BPU_OK) throw Error("hb_bpu_core_open of core " + std::to_string(core) + " failed: " + std::to_string(rc));
    r.coreOpen[core] = true;
  }
  return r.core[core].opaque;
}

uint32_t coreCount() {
  static const uint32_t n = hb_bpu_core_num();
  return n;
}

int32_t corePhysical(uint32_t core) { return hb_bpu_core_phy_idx(core); }

uint64_t taskTryAlloc(int* code) {
  Registry& r = reg();
  bool fail = false;
  {
    std::lock_guard<std::mutex> l(r.mu);
    ensureLive(r);
    ensureAtexit(r);
    if (r.failTaskIn && --r.failTaskIn == 0) {
      fail = true;
      if (r.failTaskCount > 1) {   // the next ones fail too
        --r.failTaskCount;
        r.failTaskIn = 1;
      }
    }
  }
  hb_bpu_task_t t{};
  const int rc = fail ? BPU_NOMEM : hb_bpu_task_alloc(&t, TASK_TYPE_TRIG_TASK);
  if (code) *code = rc;
  if (rc != BPU_OK) return 0;
  std::lock_guard<std::mutex> l(r.mu);
  r.tasks.insert(t.opaque);
  return t.opaque;
}

uint64_t taskAlloc() {
  int rc = 0;
  const uint64_t t = taskTryAlloc(&rc);
  // The task ids behind this are shared by every process on the board: 1022 of them.
  if (!t)
    throw Error("hb_bpu_task_alloc failed (" + std::to_string(rc) + "): the board is likely out of BPU task ids (1022 "
                "for every process on it; this process holds " + std::to_string(liveTasks()) + ")");
  return t;
}

void taskFree(uint64_t task) {
  if (!task) return;
  Registry& r = reg();
  {
    std::lock_guard<std::mutex> l(r.mu);
    if (!r.tasks.erase(task)) return;
  }
  const hb_bpu_task_t t{task};
  if (hb_bpu_task_status(t) == TASK_PROCESS) hb_bpu_task_cancel(t);
  hb_bpu_task_free(t);
}

void taskConfigure(uint64_t task, uint64_t descVa, uint32_t descSize) {
  const int rc = hb_bpu_task_pt_config(hb_bpu_task_t{task}, reinterpret_cast<void*>(descVa), descSize);
  if (rc != BPU_OK) throw Error("hb_bpu_task_pt_config rejected a task descriptor: " + std::to_string(rc));
}

void taskSetPriority(uint64_t task, uint32_t prio) {
  const int rc = hb_bpu_task_set_prio(hb_bpu_task_t{task}, prio);
  if (rc != BPU_OK) throw Error("hb_bpu_task_set_prio failed: " + std::to_string(rc));
}

int taskSubmit(uint64_t task, uint32_t core) {
  return hb_bpu_core_process(hb_bpu_core_t{coreHandle(core)}, hb_bpu_task_t{task});
}
int taskWait(uint64_t task, int timeoutMs) { return hb_bpu_task_wait(hb_bpu_task_t{task}, timeoutMs); }
void taskCancel(uint64_t task) { hb_bpu_task_cancel(hb_bpu_task_t{task}); }

void taskBindCore(uint64_t task, uint32_t core) {
  uint32_t got = UINT32_MAX;
  const int rc = hb_bpu_task_bind_core(hb_bpu_task_t{task}, hb_bpu_core_t{coreHandle(core)}, &got);
  if (rc != BPU_OK) throw Error("hb_bpu_task_bind_core to core " + std::to_string(core) + " failed: " + std::to_string(rc));
  if (got != core)
    throw Error("hb_bpu_task_bind_core: asked for core " + std::to_string(core) + ", bound to " + std::to_string(got));
}

namespace {
// libbpu's core lock is held by the process: two threads of it must not take it at once.
std::mutex& coreLockMutex() {
  static std::mutex m;
  return m;
}
}  // namespace

CoreLock::CoreLock(uint32_t mask) {
  coreLockMutex().lock();
  hb_bpu_core_lock_t l{};
  const int rc = hb_bpu_core_lock(&l, mask, BPU_CORE_LOCK_DEFAULT);
  if (rc != BPU_OK) {
    coreLockMutex().unlock();
    throw Error("hb_bpu_core_lock failed: " + std::to_string(rc));
  }
  lock_ = l.opaque;
}
CoreLock::~CoreLock() {
  hb_bpu_core_unlock(hb_bpu_core_lock_t{lock_});
  coreLockMutex().unlock();
}

uint64_t liveBytes() {
  Registry& r = reg();
  std::lock_guard<std::mutex> l(r.mu);
  return r.bytes;
}
uint64_t liveTasks() {
  Registry& r = reg();
  std::lock_guard<std::mutex> l(r.mu);
  return r.tasks.size();
}
void failMemAllocation(uint32_t n) {
  Registry& r = reg();
  std::lock_guard<std::mutex> l(r.mu);
  r.failMemIn = n;
}
void failTaskAllocation(uint32_t n, uint32_t count) {
  Registry& r = reg();
  std::lock_guard<std::mutex> l(r.mu);
  r.failTaskIn = n;
  r.failTaskCount = n ? count : 0;
}

bool released() {
  Registry& r = reg();
  std::lock_guard<std::mutex> l(r.mu);
  return r.released;
}

void releaseAll() {
  Registry& r = reg();
  std::unordered_set<uint64_t> tasks;
  std::vector<std::pair<uint64_t, uint64_t>> maps;
  std::unordered_map<uint64_t, uint64_t> mem;
  std::vector<hb_bpu_core_t> cores;
  std::unordered_set<uint64_t> sram;
  bool hbMemOpen = false;
  {
    std::lock_guard<std::mutex> l(r.mu);
    if (r.released) return;
    r.released = true;
    tasks.swap(r.tasks);
    maps.swap(r.maps);
    mem.swap(r.mem);
    sram.swap(r.sram);
    hbMemOpen = r.hbMemOpen;
    r.hbMemOpen = false;
    r.bytes = 0;
    for (uint32_t c = 0; c < kMaxCores; ++c)
      if (r.coreOpen[c]) {
        cores.push_back(r.core[c]);
        r.coreOpen[c] = false;
      }
    if (r.allOpen) {
      cores.push_back(r.all);
      r.allOpen = false;
    }
  }
  for (uint64_t t : tasks) {
    const hb_bpu_task_t h{t};
    if (hb_bpu_task_status(h) == TASK_PROCESS) hb_bpu_task_cancel(h);
    hb_bpu_task_free(h);
  }
  for (const auto& mp : maps) hb_bpu_unmap(hb_bpu_map_t{mp.first, mp.second});   // before the core closes
  for (const auto& m : mem) hb_bpu_mem_free(m.first);
  for (uint64_t va : sram) hbMem().free(va);
  if (hbMemOpen) hbMem().close();
  for (const auto& c : cores) hb_bpu_core_close(c);
}

}  // namespace detail

void shutdown() { detail::releaseAll(); }
uint64_t allocatedBytes() { return detail::liveBytes(); }

}  // namespace bpurt
