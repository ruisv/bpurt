# Changelog

**English** | [简体中文](CHANGELOG.zh.md)

All notable changes to bpurt are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the major version is 0, a minor
version may change the ABI: the library's soname carries major and minor (`libbpurt.so.0.3`).

<!-- This file is published as it is: write it at a publishable register. No local filesystem
     paths, machine names or customer references, and no links to documents that are not
     published alongside it. The Chinese changelog (CHANGELOG.zh.md) follows this one version for
     version and entry for entry. -->

## [Unreleased]

## [0.3.1] — 2026-12-20

The ABI is unchanged (`libbpurt.so.0.3`): programs built against 0.3.0 — BLLM 0.13.0 and bcdl
0.12.1 among them — use this version without being rebuilt.

### Added
- **The S600's on-chip L2 memory (L2M): graphs compiled with `max_l2m_size` run.** The S600's BPU
  has 24 MiB of it, and such a graph keeps some temporaries there; a graph compiled for four cores
  has one such space per core, and each core's task addresses all four. These graphs used to be
  refused ("memory space region_6000 is not in DDR"), so BLLM ran them on libdnn, which needs
  `HB_DNN_USER_DEFINED_L2M_SIZES` set before it starts. bpurt now takes the L2M as the vendor
  runtime does: one 6 MiB partition per core from hb_mem's SRAM heap, mapped for every core, and
  the spaces laid out by the vendor's rule (in the order the node lists them, each in the first
  partition with room for it, at the file's alignment, every node from the start). Nothing has to
  be set.
  - A process has one L2M, taken when a graph first needs it and given back when the last graph
    using it goes. Graphs that use it take turns with each other whatever their Scratch.
  - The L2M belongs to the whole board: what one process holds, no other can have. A Graph that
    cannot get it throws `bpurt::Error` when it is built. The vendor runtime keeps its share until
    its process ends.
  - Checked on an S600 (system software 5.1.0) against samples compiled for one, two and four
    cores: the 17 task descriptors the vendor runtime built for them, byte for byte; their outputs,
    bit for bit, also from two threads at once; the failure paths; 300 runs in a row.
  - PaddleOCR-VL-1.8's four-core build through BLLM: replies to 145 layout elements word for word
    libdnn's, decode 162–170 → 189–199 tok/s, the vision tower 98–114 → 94–110 ms per image.

### Changed
- `bpurt_compare` runs libdnn in a child process for a file with L2M temporaries, because libdnn
  holds the L2M until its process ends. It sets `HB_DNN_USER_DEFINED_L2M_SIZES=6:6:6:6` unless that
  is already set. `--fail` also makes the L2M allocation fail.

## [0.3.0] — 2026-12-19

The library's soname is now `libbpurt.so.0.3`: a program built against 0.2 must be rebuilt.
Nothing in the 0.2 API was removed or changed, so rebuilding is all it takes; BLLM 0.13.0 and
bcdl 0.12.1 are built against this version.

### Added
- **`bpurt::ops`: int8 matrix multiply on the BPU's tensor engine, every element the exact int32
  sum** (`include/bpurt/ops.h`; Python `bpurt.ops.gemm_s8(a, b)`). `gemmS8S32(M, N, K, A, lda, B,
  ldb, C, ldc)` takes any sizes, any alignment, ordinary or BPU memory. The board has no compiler,
  so the BPU half is a pack of 32 tile graphs compiled offline (`ops/gemm_nashm.hbm`, 1.0 MB,
  installed in `<prefix>/share/bpurt/ops`; `tools/ops/gen_gemm.py` makes it again byte for byte):
  squares of 2048, 1024 and 512, short-and-wide and tall-and-narrow tiles, each for a ladder of K up
  to 8192. A call uses one tile shape: A and B are copied into BPU memory block by block,
  zero-padded, while the tile before runs; two tiles are in flight, and the CPU copies finished
  tiles into C and adds the sums over K past the largest tile. Sizes the BPU would not win run on
  a new CPU kernel (the int8 dot product, every core). `Device::Auto` picks from an estimate built
  on each tile's measured time; `lastGemm()` says what a call did and where its time went.
  - Exact on both devices: `bpurt_ops_test check` compares every element with an int64 reference —
    random values, ±128 extremes, sizes off the tile grid, misaligned rows, K cut into up to 18
    chunks, K = 131071 (the largest whose sums cannot overflow) and past it, where both devices wrap
    alike.
  - RDK S100P, the whole call, median, against the new CPU kernel on six cores (`Auto` picked the
    faster device in every row; the crossover is near 448³):

    | M × K × N | CPU, 6 threads | BPU | |
    |---|---|---|---|
    | 384 × 384 × 384 | 0.20 ms | 0.26 ms | the CPU is used |
    | 512 × 512 × 512 | 0.47 ms | **0.29 ms** | 1.6× |
    | 1024 × 1024 × 1024 | 3.30 ms | **0.68 ms** | 4.8× |
    | 2048 × 2048 × 2048 | 24.9 ms | **2.33 ms** | 10.7× |
    | 4096 × 4096 × 4096 | 196 ms | **13.7 ms** | 14.3× |
    | 32 × 4096 × 4096 | 7.07 ms | **1.65 ms** | 4.3× |
    | 128 × 4096 × 4096 | 11.6 ms | **1.71 ms** | 6.8× |
    | 512 × 4096 × 4096 | 29.5 ms | **2.82 ms** | 10.4× |
    | 4096 × 4096 × 128 | 7.38 ms | **1.45 ms** | 5.1× |
    | 4096 × 256 × 4096 | 23.1 ms | **4.90 ms** | 4.7× |

    numpy on the same board: 2048³ in float32 (through its BLAS, exact only below 2^24) 96.6 ms,
    1024³ in int32 4956 ms; `bpurt.ops.gemm_s8` 2.34 ms and 0.76 ms.
  - Not on the S600. Its tensor engine keeps about 16 significant bits once a sum passes 2^16
    (measured with s32 and f32 outputs alike; constant inputs still come out exact), so it cannot
    give exact int32 sums; there `gemmS8S32` runs on the CPU cores (2048³ in 9.1 ms on 16 threads).
  - Not built, and why:
    - convolution: the BPU is fast at it as a graph compiled for the layer, which hb_compile already
      makes. Through im2col a 128 × 128 × 64 3×3 layer becomes a 16384 × 576 × 64 product: 2.1 ms on
      the BPU against 2.6 ms on the CPU, before the im2col itself;
    - element-wise operations, transposes and reductions: the BPU reads and writes memory no faster
      than four CPU cores, and every run costs about 0.15 ms;
    - s8 or f32 outputs: a scale is compiled into the graph; convert the exact s32 instead.
- **A graph that needs more BPU task ids than the board has left still runs.** Every BPU node
  keeps a libbpu task for each core it runs on, configured once. The ids behind tasks are 1022
  for every process on a board, and a graph compiled for four cores with many nodes takes
  hundreds of them (the S600 Qwen3.5-4B prefill takes 868). When the board has too few left, or
  the graph alone needs more than 1022, the graph now keeps one task per core instead and points
  it at each node's descriptor as the node is submitted; a graph has one node on the BPU at a
  time. `BPURT_TASK_RING=1` makes every graph do that, which leaves ids to other programs: libdnn
  takes every task of a graph for each of its runs, and fails when the ids are gone. Outputs are
  the same bit for bit; each node costs about 9 µs more per core.
  - On an S600, segment probes with 301 BPU nodes compiled for four cores (1,204 tasks) and with
    1,101 one-core nodes, which libdnn cannot run, run on 4 and 1 tasks, with the same outputs on
    every run. The one with 251 four-core nodes (1,004 tasks) gives libdnn's outputs both ways,
    in 57.8 ms with a task per node and core and in 66.7 ms with one per core (medians).
  - With the ring forced, every multi-core SPU sample and every one-core one on each core gives
    the simulator's outputs; on an S100P, the Qwen3.5-0.8B and 2B prefills (199 nodes) take
    169.4 → 171.2 ms and 192.2 → 193.9 ms.
  - When a task cannot be had at all, the error now says how many this process holds.
- `bpurt_turn_test` (two multi-core graphs from two threads, at one priority and at two), and
  `bpurt_compare --wrap-regions` (inputs and outputs in one external buffer larger than an ION
  region; no script runs it, see CONTRIBUTING). Run once on an S100P with a buffer of 5184 MiB
  over two regions, the depth model's outputs were bit-identical at its start, middle and end,
  but releasing the buffer made the driver log "Failed to unmap previous" for the BPU's mapping.
  That line has preceded a kernel crash on that board, so the board was rebooted, and the
  documentation of `ExternalMemory` now says to keep wrapped buffers within one region.

### Changed
- **Nodes compiled for several cores overlap within a process when they run at one priority.** A
  process had them one at a time, because two that overlap at different priorities can wait for
  each other forever. At one priority they cannot: each node's tasks reach all its cores with no
  other node's in between, and every core takes them in that order (on an S600 about 850
  interleavings at one priority, none stuck). Nodes at different priorities still go one at a
  time, first come, first served. Two four-core graphs looping in two threads on an S600 (TopK
  over 256 rows, and a single TopK): 168.6 → 180.3 runs/s each; a four-core and a two-core one:
  95.0 → 101.4; every output right and no timeout.

### Fixed
- **An output whose memory space holds its elements but not its type's rounding runs.** TopK 900
  of 4096 compiled for two or four cores (f32 [1,900], 3,600 bytes) gets an output space of
  3,712 bytes while its type, rounded to 256, says 3,840, and bpurt refused the file. Only the
  elements must fit now, and `TensorInfo::byte_size` is then what the space holds from the
  tensor on. On an S600 the three of the four builds that libdnn runs the same way every time
  give the simulator's outputs on 30 runs out of 30 and libdnn's bit for bit, with descriptors
  byte-identical to the vendor runtime's; the fourth (toolchain 4.4.8, four cores) gives
  different outputs from run to run on libdnn too, as on bpurt: a race in that compiled file.

## [0.2.1] — 2026-12-18

Files from toolchain 4.7.5 that put Sort on the CPU, and nodes that call SPU code on an S600 —
compiled for one core or for several — now run on bpurt too, bit for bit. The ABI is unchanged:
programs built against 0.2.0 take this library as it is.

### Added
- **A CPU kernel for `native::Sort`.** From toolchain 4.7.5 on, the compiler puts Sort on the
  CPU (4.4.8 put it on the SPU), and bpurt refused such files at load, so the programs built on
  it ran them on libdnn instead; they now run on bpurt, bit for bit. The vendor's kernel makes
  each row along the sorted axis into pairs (value, index), the index narrowed to the type of
  the index output, and sorts them with libstdc++'s `std::sort`, or `std::stable_sort` when
  `stable` is set, under `a.v < b.v || (a.v == b.v && a.i < b.i)` (`a.v > b.v` when
  descending). Equal values therefore keep their index order in both directions, -0.0 ties with
  0.0, and the values written are the input's own bits. A NaN compares false with everything, so
  where NaNs end up is decided by every step of the two algorithms: bpurt sorts the rows that
  hold one by the same steps (the introsort's pivots, partitions and heap-sort fallback; the
  merge sort's runs of 7 and its merges), and every other row, which has one sorted order only,
  as 64-bit keys (radix-sorted from 48 elements on).
  - f32, f16, s8, s16, s32 and s64 values; s8, s16, s32 and s64 indices; any axis, strided rows.
  - Found by calling the vendor's kernel: on 5040 rows of 1 to 4097 elements with NaNs (from
    none to all), ties, ±0 and inf, it gives what `std::sort` / `std::stable_sort` give under
    that comparison, and every other candidate — `std::pair`'s `operator<`, the value alone,
    descending as ascending reversed, NaN as the largest value, the two algorithms swapped —
    differs on more than a thousand of them.
  - `bpurt_kernels_vs_stock` has 785 Sort cases, both outputs and their padding compared byte
    for byte: every value type with every index type; ties, ±0, NaNs of either sign, quiet and
    signalling, ±inf, subnormals; sorted, reversed and equal rows; rows of 1 to 70,000 elements;
    rows built with McIlroy's adversary to drive the introsort into its heap sort, also over
    pairs that tie; the padded rows and the axes the compiler hands the node; rows split across
    threads; indices narrowed past their type; and the types and attributes that must be
    refused. Each of 18 changes to the kernel that alter a result makes it fail.
  - On an S100P, 32 small files from toolchain 4.7.5 with a CPU Sort (each value type, both
    directions, stable or not, the last, a middle or the first axis, s8 to s64 indices, rows a
    BPU node padded, quantised graphs, whose Sort is given dequantised f32) are bit-identical to
    libdnn on three input seeds; a 50-run soak leaves every output and the memory held
    unchanged, and the failure paths hold. Kernel against kernel (medians, a different input
    every run, one core), bpurt's is 1.8–5.1x as fast as the vendor's on the shapes these
    files hand it, and 7.6x on a row of 5000 (444 → 59 µs). Whole files, libdnn → bpurt,
    medians, each in its own process in turn: 0.055–0.057 → 0.013 ms ([1,8,64] f32),
    0.072–0.077 → 0.006 ms ([2,300] s16), 0.57 → 0.061 ms ([1,5000] f32), and, with BPU
    nodes around the Sort, 0.56–0.57 → 0.37–0.42 ms.
  None of the 204 model files on the test board — the 77-file regression set, BCDL's and
  BLLM's among them — has a CPU Sort, so nothing else changes.
- **Views of one result of a node with several.** When a Sort along a middle or the first axis
  has nothing else on the CPU around it (the compiler transposes on the BPU, so that the node
  sorts along the last axis), its results go on through `native::View(Tensor, Tensor)` nodes:
  views that list both results as their inputs and lie on one of them. Such a view is now taken
  as nothing to do, as a view on its one input already was: the vendor's View kernels, for one to
  four inputs, all return without touching memory (`bpurt_kernels_vs_stock` checks that they
  write nothing). A view whose output lies elsewhere is still refused. None of the 204 model
  files on the test board has a view with several inputs.
- **SPU calls in nash-p files: nodes that call SPU code now run on the S600 too.** Each BPU core
  gets a copy of the SPU code of its own, placed as the vendor runtime places them, because each
  core's firmware links the copy it runs for the addresses that core sees, and the S600's four
  cores see the same memory at four different addresses. On a one-core board this is the single
  copy it always was. Checked on an S600 with five models with one SPU call each (two TopKs the
  compiler built, three kernels of our own in a TopK's place):
  - the descriptors and SPU tables built for cores 0, 2 and 3 are byte-identical to the vendor
    runtime's;
  - outputs are identical to the toolchain's simulator on all four cores, about 1,400 runs: one
    core per process; one process on all four cores, with a graph per core, with `kAnyCore`
    graphs on four threads, and loading, running and releasing on every core in turn; each copy
    was linked by its own core, at that core's address;
  - libdnn gives the same outputs. The model with a 900-of-4096 TopK: 1.41 ms on libdnn,
    1.17 ms on bpurt (medians of 200 runs, alternating, the same harness for both).
- **SPU calls in nodes compiled for several cores (nash-p).** In such a node every core's task makes
  calls of its own (the file names the core of each), and the vendor runtime gives each core's
  descriptor only that core's calls, with that task's count of them; bpurt now does the same.
  Checked on an S600 with 28 such files (seven TopK graphs, chained, side by side and on many
  rows, each built for two and for four cores by two toolchain releases):
  - the descriptors, variable tables and SPU tables built for every core of nine of them, 28
    descriptors in all, are byte-identical to the vendor runtime's;
  - 23 of them give outputs identical to the toolchain's simulator, 30 runs each, and
    bit-identical to libdnn's; one process running a four-core SPU graph beside one-core SPU graphs
    on every core, from four threads, 240 runs, all identical, each core's copy of the code linked
    by that core;
  - the four builds of the 900-of-4096 TopK are refused, for a reason unrelated to the SPU: their
    f32 output's stated size (3,840 bytes, padded) is larger than the output memory space the
    multi-core build gives it (3,712). One more has no simulator reference (the simulator crashes
    on it).

### Changed
- **The synchronisation points of an SPU call are read from the file.** Fields 4, 5 and 6 of a call
  are the points where the SPU meets the node's instructions before and after it — the core's
  hardware buffer counters, waited on or counted up — and the core whose task makes the call. The
  SPU table's records are now built from them instead of being written out as constants. Every
  file seen uses the same pair, a wait on counter 2 before the call and a count-up of counter 3
  after it; files with any other are refused. 20 more nash-m models (ten call layouts — three calls
  in a chain, two independent calls, TopK and Sort in either order, a call first or last in its
  node, tensor-engine work between two calls, small and wide TopKs — each from two toolchain
  releases) give descriptors and tables byte-identical to the vendor runtime's, and all 20 give
  outputs identical to the simulator and to libdnn (the two from 4.7.5 that put Sort on the CPU
  through the new Sort kernel). The 77-file regression stays bit-identical.

### Fixed
- **The SPU code entry of a descriptor for cores 1–3 now carries the CPU address of copy 0**, as the
  vendor runtime's does; its device and host addresses are, as before, those of that core's own
  copy, which is the one the firmware links. The firmware does not use the CPU address (outputs
  were right before), but the descriptors now match the vendor runtime's byte for byte on every
  core. `bpurt_desc_dump --against` now builds that entry the way a graph does instead of taking
  it from the capture, which had hidden the difference.

## [0.2.0] — 2026-12-17

Every model file on the test RDK S100P that the vendor runtime runs — BCDL's, BLLM's and the
77-file regression set — now runs on bpurt, bit for bit; only nash-p files, which need an S600,
are refused there.

### Added
- **CPU kernels for LayerNorm, Linear and block-quantized MatMul.** The vendor runtime runs these
  operators on scalar reference kernels; bpurt now has its own, each giving the vendor's results
  bit for bit. The formulas were found by calling the vendor's kernels on inputs built to tell the
  candidates apart (ties, rounding, saturation, overflow, NaN).
  - `native::LayerNorm` and `LayerNormNoAffine`, f32 and f16, over any set of axes.
  - `native::Linear`, f32 and f16. In f16 each step is computed in float and rounded to f16, as
    the vendor's kernel does, rather than as one fused f16 operation.
  - `quant::BlockQuantize` (one block per row) and `native::BlockQuantizedTransRhsMatmul`, the
    latter on int8 dot products.
  - `native::Cast` from s64 to s16, and CPU nodes with more than one output.
  - `native::MatMul` also takes 2-D operands, leading dimensions folded into one batch, and a
    batch broadcast.

  Kernel by kernel, the new ones are 6–16x faster than the vendor's. On an S100P, end to end and
  bit-identical to libdnn:

  | model | libdnn | bpurt |
  |---|---|---|
  | an OSNet with InstanceNorm | 80.9 ms | **8.4 ms** |
  | a ResNet-18 classifier | 0.93 ms | **0.85 ms** |
  | a block-quantized linear benchmark | 13.1 s | **0.92 s** |

  `bpurt_kernels_vs_stock` (needs the vendor's kernel headers, `-DBPURT_HBTL_INCLUDE_DIR`) repeats
  the comparison on the board, kernel against kernel. The 77-file regression stays bit-identical.
- **`GraphOptions::matmul`** chooses how f32 `native::MatMul` nodes are computed:
  `MatMulKernel::Stock`, the default, is bit-identical to the vendor's kernel; `MatMulKernel::Fused`
  is the faster one with fused multiply-adds, the kernel of BLLM's CPU plugin for the vendor
  runtime. Python: `Graph(matmul="stock" | "fused")`.
- **SPU calls: BPU nodes that run code on the BPU's RISC-V core.** The compiler puts Sort and TopK
  on the SPU, the RISC-V core inside the BPU, as one shared object per file that the node's own
  instructions call. The BPU firmware loads and links that code itself; bpurt hands it a copy of
  the code and the two tables it needs (the calls' variables and the calls themselves). Accepted is
  only what was seen — nash-m files, one task per node, arguments with static shapes of type s8,
  s16, f16 or f32 — and anything else is refused with the reason. Checked against the vendor
  runtime: the descriptors and tables it built for 21 nodes (17 with SPU calls: twelve small TopK /
  Sort models from two toolchain releases, four detection models with a 900-of-4096 TopK, one
  vision tower with two Sorts) come out byte for byte. On an S100P, bit-identical to libdnn:
  - four detection models with an SPU TopK: 27.2 / 47.1 / 26.3 / 63.5 ms on libdnn,
    27.2 / 47.0 / 26.2 / 51.0 ms on bpurt; 50-run soaks unchanged, memory steady;
  - five SigLIP variants with an SPU Sort and CPU LayerNorm / Linear / Cast: 2.3–2.4x faster
    (29.6 → 12.3 ms, 70.9 → 31.1 ms), and 15x where f16 Linear runs on the CPU (52.6 → 3.5 s).

  The firmware keeps state about the code it has linked, and within one process a model loaded,
  run, released and loaded again hung the BPU on its next run. The copy of the SPU code and its
  tables are therefore made once per process and content, shared by models and graphs with the
  same bytes, and kept until exit. Across processes there is no such problem: with another process
  keeping the BPU busy, 24 processes ran SPU models one after another under bpurt (and 8 under the
  vendor runtime), every output identical and every wait returning.
- **`Graph::reset()` and `Graph::broken()`.** A run that failed on the BPU (a timeout, say) cancels
  its tasks and leaves the graph broken; until now the only way on was to build the graph again.
  `reset()` frees the cancelled tasks, and the next run allocates and configures new ones from the
  same descriptors. Buffers and bindings stay. Python: `Graph.reset()`, `Graph.broken`.
  `bpurt_reset_test` makes a run fail with a 1 ms timeout, checks that the graph is broken and
  refuses to run, resets it and checks that the next run gives the earlier outputs bit for bit, ten
  times over: on an S100P (a PointPillars backbone) all held, with the BPU memory bpurt holds
  unchanged.
- **`cv::Mat` and numpy arrays in BPU memory, bound to graphs without a copy.**
  - `Buffer::containing(p)`: the live Buffer whose memory holds CPU address `p`, and the offset in
    it, so memory passed around as a plain pointer can be bound to a graph.
  - `include/bpurt/opencv.h` (header-only; bpurt does not link OpenCV; OpenCV 4 and 5): a
    `cv::MatAllocator` whose Mats live in BPU memory, which can be made OpenCV's default; `mat()`,
    and `matFor(TensorInfo)` for a Mat laid out as a graph's image tensor; `bufferOf()` for any Mat
    in BPU memory, ROIs included; `bindInput()` / `bindOutput()`, which set strides given at run
    time from the Mat's step; `clean()` / `invalidate()`.
  - Python: `bpurt.empty()`, `empty_for(tensor)`, `buffer_of()`, `clean()`, `invalidate()`; and
    `Graph.bind_input` / `bind_output` take numpy arrays in BPU memory (strides given at run time
    from the array). `cv2` writes such arrays in place (`dst=`).

  On an S100P an NV12 frame converted by OpenCV straight into Mats bound to a YOLO graph gives the
  outputs that copying the same pixels into the graph's own inputs gives, bit for bit, also with
  the Y plane a ROI of a wider frame (`bpurt_opencv_test`); with OpenCV 4 on an S600 as well.
- **`GraphOptions::core = kAnyCore`: each run of a one-core graph picks the least busy core.** The
  graph keeps a descriptor and a task for every core, and each run goes to the core with the fewest
  runs of this process in flight (ties taken in turn). Several such graphs, each with its own
  Scratch, run from threads or streams spread themselves over the cores. `RunStats::core` records
  where a run went. Python: `Graph(core=bpurt.ANY_CORE)` and `last_run["core"]`.
  `bpurt-run perf --cores K --any` measures it. On an S600 (yolo11n, yolov5x; 8 graphs × 40 runs,
  `bpurt_anycore_test`) each core took exactly a quarter of the runs, every output bit-identical,
  and the throughput equals hand-placed graphs (yolov5x on 4 cores: 473 vs 474 runs/s). On a board
  with one core, `kAnyCore` is core 0.
- **`BPURT_REFUSE=a.hbm:b.hbm`** refuses the files listed (by real path) like any other, with the
  reason "listed in BPURT_REFUSE". Programs built on bpurt that take another way for a file bpurt
  cannot run (BCDL and BLLM fall back to the vendor runtime) can test that way with any model.
- `bpurt_desc_dump` writes and compares the SPU tables of nodes that call SPU code too.

### Changed
- **The default f32 MatMul is the vendor's own, bit for bit.** In 0.1, `native::MatMul` ran on
  fused multiply-adds (the kernel of BLLM's CPU plugin), which is not bit-identical to libdnn's
  kernel. That kernel is now `MatMulKernel::Fused`, to be asked for; a program that wants 0.1's
  results sets it.
- **ABI:** `GraphOptions` gained a member (`matmul`), so code built against 0.1 must be rebuilt;
  the library's soname moves to `libbpurt.so.0.2`.
- `bpurt_desc_dump` no longer compares the 4 bytes between a descriptor's crc and its total size:
  they are padding the vendor runtime does not write.

### Fixed
- The build tree's Python package (`build/python/bpurt`) follows edits to `bpurt/__init__.py`; it
  was copied only when the extension module was relinked.

## [0.1.0] — 2026-12-16

The first version: the BPU graph runtime as a library of its own, so that BLLM, BCDL and other
programs share one copy per process.

### Added
- **The runtime** (`include/bpurt/runtime.h`), over libbpu alone — no libdnn, libhbrt4 or libhbtl;
  it can share a process with libdnn.
  - Reads `.hbm` files itself (graphs, tensors, nodes, memory spaces, relocations) and copies a file
    into BPU memory once, its graphs sharing the weights; a file over `LoadOptions::one_block_max`
    is loaded as two blocks, its constants and the rest.
  - Builds one libbpu task descriptor per BPU node at load time, then only resubmits it.
  - Runs the CPU nodes between BPU segments on its own kernels, each bit-identical to the vendor's:
    quantize / dequantize, Cast, ReduceSum, Softmax, Resize2dBilinearNHWC, Greater, ScatterND,
    GatherND and views over the same bytes; f32 rank-3 MatMul with fused multiply-adds (the kernel of
    BLLM's CPU plugin). Anything else is refused at load, with the reason.
  - `Model`, `Graph` (`run()`, or `submit()` / `wait()`), `Buffer` (`create()`, and `wrap()` for
    memory from the vendor's hb_mem allocators), `Scratch`; image inputs whose row strides are
    given at run time (`setInputStrides()`); the scales of quantised tensors from the vendor's LLM
    toolchain; task priorities; `allocatedBytes()` and `shutdown()`.
  - A shared library on purpose: a process holds one copy, which owns the BPU core handle, the
    record of every BPU allocation (released at exit) and the turn-taking between multi-core graphs.
- **Streams and events** (`include/bpurt/stream.h`): an in-order queue per stream, emptied by the
  stream's own thread — graph launches with their buffers, host functions, event records and
  waits. Failures are sticky and travel through events; `synchronize()` reports one once.
  `RunOptions::clean_inputs` writes the inputs back before a run. `device()`: the board, its BPU
  cores and the code bpurt runs on it.
- **Several cores**: `GraphOptions::core` puts a graph compiled for one core on another core of a
  board that has several (the S600); for core 2 the descriptor is byte-identical to the one the
  vendor runtime builds. One graph per core, each on its own stream, scales on the S600: 32 frames
  of yolov5x 263.8 ms on one core, 133.1 ms on two, 68.8 ms on four.
- **`RunOptions::timeout_ms`** bounds each BPU segment of one run (0 keeps the graph's
  `GraphOptions::timeout_ms`), for callers whose API takes a timeout per call.
- **`Model::describe()`** applies the board checks loading applies, so a file the board cannot run
  says so before it is loaded. **`Model::fileDescription()`**: the file's own description — what
  the vendor runtime's `hbDNNGetHBMDesc` returns, the configuration its LLM toolchain embeds in a
  language model — read without loading the file; bytes as libdnn gives them (checked on four
  files, two of them without one).
- **`version()`** and the generated **`bpurt/version.h`** (`BPURT_VERSION` and its parts): the
  version loaded and the version compiled against.
- **Timeline**: `BPURT_TRACE=<file.json>` (or `traceStart()` / `traceStop()`) records, in the Chrome
  trace event format for Perfetto, every graph run, every BPU node on a track per core, every run of
  CPU nodes named by its operators, and stream host functions and waits. Off, it costs one relaxed
  atomic load per step.
- **The Python package** (`import bpurt`): `Model`, `Graph`, `Buffer`, `Scratch`, `Stream`, `Event`
  and the status and trace functions. Inputs and outputs are numpy views straight onto BPU memory,
  with the tensor's own strides, kept alive by the buffer they view; `Graph.__call__` copies inputs
  in and outputs out. Calls that wait for the BPU release the GIL; Python callables queued on a
  stream run with the GIL held, and a Python exception becomes the stream's failure.
  `bpurt.__version__`, `Graph.run(timeout_ms=...)`, `Model.file_description()`.
- **BPU memory and load** (`include/bpurt/status.h`): `bpuMemory()`, `bpuMemoryOf()` and
  `bpuStatus()` read /proc and sysfs only. **`bputop`**, a BPU monitor built on them, needs no hobot
  library.
- **`bpurt-run`** describes a model (inputs, outputs, CPU operators, whether it runs here) or times
  it on random inputs: latency, and throughput with one copy per core under `--cores`. Installed, it
  finds `libbpurt` beside it (`$ORIGIN/../lib`), also in a conda environment.
- **Tests on the board**: `bpurt_compare` (every output against libdnn, byte for byte; timing,
  soak, priority and failure paths) and `tests/board_test.sh` over a set of models;
  `bpurt_stream_test`; `bpurt_desc_dump`; `tests/test_python.py`, which with `BPURT_REF_PYTHON`
  compares every output element with the vendor's Python runtime.
- **Packaging**: `find_package(bpurt)` (target `bpurt::bpurt`) and a pkg-config file.

[Unreleased]: https://github.com/ruisv/bpurt/compare/v0.3.1...HEAD
[0.3.1]: https://github.com/ruisv/bpurt/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/ruisv/bpurt/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/ruisv/bpurt/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/ruisv/bpurt/compare/ecc3a8cb9dfc776bd1b37b75f0dcc36258b8320d...v0.2.0
[0.1.0]: https://github.com/ruisv/bpurt/tree/ecc3a8cb9dfc776bd1b37b75f0dcc36258b8320d
