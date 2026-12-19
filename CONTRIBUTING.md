# Contributing to bpurt

**English** | [简体中文](CONTRIBUTING.zh.md)

Thanks for your interest in bpurt — contributions are welcome: a bug report, a fix, a CPU kernel
for an operator bpurt refuses today, support for something a model file carries that bpurt does not
yet understand, a test, or a docs improvement. This guide covers how to build, test and submit
changes, and the rules that keep bpurt's outputs the vendor runtime's, bit for bit.

By contributing you agree that your contributions are licensed under the project's
[Apache License 2.0](LICENSE).

## Table of contents

- [The one hard constraint: build and test on the board](#the-one-hard-constraint-build-and-test-on-the-board)
- [Project layout](#project-layout)
- [Build](#build)
- [Tests](#tests)
- [The acceptance line: bit-identical to libdnn](#the-acceptance-line-bit-identical-to-libdnn)
- [Refuse what is not understood](#refuse-what-is-not-understood)
- [CPU kernels stay bit-exact](#cpu-kernels-stay-bit-exact)
- [Working safely on the board](#working-safely-on-the-board)
- [Coding conventions](#coding-conventions)
- [Commits and changelog](#commits-and-changelog)
- [Pull requests](#pull-requests)
- [Reporting bugs](#reporting-bugs)
- [Scope: what belongs here](#scope-what-belongs-here)

## The one hard constraint: build and test on the board

bpurt talks to libbpu, the BPU driver library in the board's OS image (`/usr/hobot`), and its tests
compare it with the vendor runtime, libdnn, which is also on the board only. Therefore:

- **The library, the tools, the tests and the Python package are built and run on an RDK S100 /
  S100P / S600 board** (aarch64, Ubuntu 22.04, GCC 11, CMake ≥ 3.22).
- **Editing works anywhere; building does not.** Off the board CMake finds no libbpu and builds only
  `bputop`, with a warning.

A typical loop is "edit on a workstation, copy the tree to the board, build and test there". A conda
environment on the board with CMake, Ninja, nanobind, numpy, pytest and OpenCV builds and runs every
target but `bpurt_kernels_vs_stock`, which also needs the vendor's kernel headers (see [Build](#build)).

## Project layout

```
include/bpurt/   public headers
  runtime.h        models, graphs, buffers: load a file, bind memory, run
  stream.h         streams and events; device()
  status.h         BPU memory and load from /proc and sysfs (standard library only)
  trace.h          the timeline
  opencv.h         cv::Mat in BPU memory (header-only)
  ops.h            int8 matrix multiply on the tensor engine (bpurt::ops)
  dnn_compat.h     hbDNNTensorProperties from a TensorInfo (header-only)
src/
  hbm_file.*       the .hbm reader (ELF + FlatBuffers; field numbers worked out from many files)
  descriptor.*     the libbpu task descriptor, byte for byte as the vendor runtime builds it
  bpu.*            the libbpu calls, and a registry of everything bpurt holds (released at exit)
  model.cc         loading, relocation, the plan of a graph, refusals
  graph.cc         binding, running, submit/wait, reset, core choice
  image.*          inputs whose strides are given at run time (NV12 planes)
  spu.cc           nodes that call code on the SPU
  cpu_kernels.*    CPU kernels (compiled with -ffp-contract=off); the formula table in cpu_kernels.h
  cpu_nn.cc        LayerNorm, Linear, block quantization, MatMul (Stock)
  cpu_sort.cc      Sort: the vendor's two sorting algorithms, step for step, for rows with NaNs
  cpu_nodes.*      how CPU nodes become kernels in a plan
  cpu/             the MatMul kernels and the worker pool
  stream.cc        streams, events, device()
  trace.cc         the timeline writer
  status.cc        bpuMemory(), bpuStatus()
  ops_gemm.cc      bpurt::ops: the kernel pack, the CPU / BPU choice, the tile pipeline
  ops_cpu.cc       bpurt::ops on the CPU: the int8 dot-product kernel and the copies around the tiles
python/          bpurt_py.cc (nanobind), bpurt/__init__.py (numpy helpers), bpurt/ops.py
tools/           bpurt_run.cc (bpurt-run), bputop.cc; ops/: the kernel pack's generator and timer
ops/             the kernel pack of bpurt::ops (gemm_nashm.hbm + its manifest), installed to share/bpurt/ops
tests/           board tests (see below)
cmake/           package config, pkg-config and version.h templates; FindHobot (tests only)
docs/            API.md, CPP_API.md (and .zh.md): the Python and C++ references
```

## Build

On the board:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

This builds `libbpurt.so`, `bpurt-run`, `bputop`, the tests, and the Python package in
`build/python` (`PYTHONPATH=build/python`).

| Option | Default | Effect |
|---|---|---|
| `BPURT_BPU_ROOT` | `/usr/hobot` | where `include/hb_bpu.h` and `lib/libbpu.so` are |
| `BPURT_BUILD_TESTS` | `ON` | the board tests |
| `BPURT_BUILD_PYTHON` | `ON` | the Python package (needs a Python with nanobind) |
| `BPURT_BUILD_BPUTOP` | `ON` | `bputop` |
| `BPURT_HBTL_INCLUDE_DIR` | empty | the vendor's CPU kernel headers (`ude/`, `hbtl/`), for `bpurt_kernels_vs_stock` |

Some tests are built only when what they need is found: `bpurt_compare` needs the vendor runtime
(libdnn, libhbucp, libhbrt4 and their headers, found under `/usr/include/hobot` and
`/usr/hobot/lib`); `bpurt_opencv_test` needs OpenCV (looked for in `$CONDA_PREFIX` too);
`bpurt_kernels_vs_stock` needs the vendor's CPU kernel headers, which the board image does not carry
— they come with the OpenExplorer toolchain (the `hbdk4_runtime_aarch64_unknown_linux_gnu_nash`
wheel); unpack it and pass `-DBPURT_HBTL_INCLUDE_DIR=<.../include>`.

## Tests

Everything runs on the board. Which ones to run depends on what you changed; anything that touches
loading, descriptors, running or a CPU kernel needs `tests/board_test.sh` over the models it affects.

**`bpurt_compare`** (`tests/compare.cc`) — bpurt against libdnn.

```bash
build/bpurt_compare <model.hbm> <graph>[,<graph>...] [mode] [options]
```

| Mode | What it does |
|---|---|
| `--check` (default) | each graph once on seeded inputs; every output compared byte for byte |
| `--pingpong K` | K steps per graph, each feeding the outputs back into the inputs of the same shape (how decode passes its caches on); every step compared |
| `--chain` | graph 1, then graph 2 reading graph 1's outputs (shared buffers), then graph 1 again; all compared |
| `--time N` | N back-to-back runs of each graph in one engine (`--engine own` or `dnn`) |
| `--soak N` | ours only: N runs per graph, every output compared with the first run's; BPU memory and tasks held, and the dma-buf memory the kernel counts, compared before and after |
| `--prio <short.hbm> <graph> [--secs S]` | a long graph in a loop at the lowest priority; the latency of a short one at the lowest and the highest |
| `--leak` | ours only: exit with everything still loaded, leaving the release to the exit handler |
| `--fail` | ours only: loading and running made to fail (missing or truncated file, unknown graph, allocations made to fail by test hooks); nothing may stay held, and the graph must still run bit-identically |
| `--fits N` | exit 0 when N blocks the size of the model's load plus 1 GiB can be allocated together (a check before loading a large model; run it under the lock) |
| `--bad-strides` | for an image input: strides that break a rule, and a buffer too small for them, must be refused and leave the graph as it was |
| `--wrap-regions [MiB]` | ours only, no image inputs: the first graph's inputs and outputs in one UCP buffer larger than the largest ION region (pieced together from several), near its start, middle and end; outputs must equal a run on the graph's own buffers. Such a buffer takes ION's scatter-gather path, which has crashed the kernel before: as root, on an idle board, and on purpose only — no script runs it. Run once on an S100P (5184 MiB over two regions): outputs bit-identical, but releasing the buffer made the driver log "Failed to unmap previous", which has preceded a kernel crash there; reboot the board after running it |
| `--info` | describe the graphs |

Options: `--engine both|own|dnn`, `--separate` (libdnn in a child process, for models too large to
hold twice), `--plugin PATH` (a CPU-kernel plugin for libdnn, e.g. BLLM's `libbllm_cpu_ops.so`;
graphs with MatMul nodes then run with `MatMulKernel::Fused` on our side, the plugin's kernel),
`--desc` (the file description against `hbDNNGetHBMDesc`), `--threads N`, `--core N`, `--seed S`,
`--tmp DIR`, `--hold`, `--dnn-prio P`, `--one-block-max MB`, `--image-check`, `--strides SPEC`,
`--one-buffer`, `--wrap` / `--wrap-plain` (inputs and outputs in UCP memory through `Buffer::wrap`),
`--async` (`submit()` here, `wait()` on another thread). The full description is at the top of
`tests/compare.cc`. Exit status 0 when every comparison is bit-identical, 1 otherwise.

**`tests/board_test.sh`** — `bpurt_compare` over a set of models:

```bash
tests/board_test.sh "model.hbm:graph[,graph2]" ...
```

For each model: a check that it fits in free BPU memory; every output of every listed graph against
libdnn (and, with `BPURT_STRIDES`, once per image layout, all layouts giving the same outputs); with
two graphs, the chain; the feed-back test; each engine timed in its own process, in turn; a soak; an
exit with everything loaded; and, with `BPURT_FAIL=1`, the failure paths.

| Variable | Default | Meaning |
|---|---|---|
| `BPURT_BUILD` | `build` | build directory holding `bpurt_compare` |
| `BPURT_PLUGIN` | — | a CPU-kernel plugin for libdnn, to match graphs with MatMul nodes exactly |
| `BPURT_CORE` | 0 | the core graphs compiled for one core run on |
| `BPURT_LOCK` | `/tmp/bpu-timing.lock` | the lock file timing runs and memory probes take |
| `BPURT_TMP` | `$TMPDIR` or `/tmp` | where reference outputs go |
| `BPURT_SEPARATE` | 1 for files over 1 GiB | 1: libdnn in a child process, so a large model is never held twice |
| `BPURT_PINGPONG` | 3 | steps for the feed-back test (0 skips) |
| `BPURT_TIME` | 30 | timed runs per engine and round (0 skips) |
| `BPURT_SOAK` | 200 | soak runs per graph (0 skips) |
| `BPURT_FAIL` | 0 | 1: also provoke load and run failures |
| `BPURT_STRIDES` | — | for image inputs: layouts, space-separated `--strides` specs, e.g. `"640 672 768,704 4096"` |

The last line says `all bit-identical, all checks passed`, and the exit status is 0, or it does not.

**The other programs**

| Program | Usage | What it checks |
|---|---|---|
| `bpurt_stream_test` | `<model.hbm> [graph] [--frames N]` | every output of every launch equals a plain `run()`; launches in order with their own buffers; two streams on separate Scratches overlap and stay correct; events hold other streams; host functions in order on the stream's thread; failures sticky and reported once |
| `bpurt_anycore_test` | `<model.hbm> [graph] [--runs N]` | 2 × cores `kAnyCore` graphs, each with its own Scratch, run N times from their own threads at once; every output equals a core-0 reference bit for bit; with several cores every core is used |
| `bpurt_turn_test` | `<a.hbm> <b.hbm> [--secs S] [--timeout MS]` | the first graph of each file (both compiled for several cores), each with its own Scratch, looping in two threads: both at priority 0, then B at 1 and at 2; every output equals a reference bit for bit and no run times out; prints the runs per second |
| `bpurt_reset_test` | `<model.hbm> [graph] [--cycles N]` | a run with a timeout far below the graph's time fails, leaves the graph `broken()`; `reset()` takes it back and the next run gives the first outputs bit for bit; BPU memory and tasks unchanged at the end |
| `bpurt_opencv_test` | `<model.hbm with an NV12 input>` | Mats from `bpurt::cv::mat()` and their ROIs found in their Buffer, memory released with the last Mat; OpenCV's own Mats in BPU memory with the allocator as default; an image converted by OpenCV into Mats bound to the graph gives the outputs of copied pixels, also with the Y plane a ROI of a wider frame |
| `bpurt_kernels_vs_stock` | `[--time]` | every CPU kernel against the vendor's own on the same tensors, padding included; cases that must be refused are refused; out-of-range indices throw. `--time` adds the time of each (min of 3; not under the lock, so indicative) |
| `bpurt_ops_test` | `check`, `time M K N [n [threads]]` or `sweep [threads]`; `BPURT_OPS_DIR=ops` from the build tree | `check`: `gemmS8S32` on the CPU and on the BPU against an int64 reference (in full, or 516 spot checks on the largest): random values, ±128 extremes, sizes off the tile grid, misaligned rows with padding, K cut into chunks, K at 131071 and past it (both devices wrap alike); nothing outside C's M × N window is written; bad arguments throw; without the pack, `Device::Bpu` throws. Exit 1 on any difference. `time` / `sweep`: medians on each device and the estimate (JSON lines) |
| `bpurt_desc_dump` | `<model.hbm> <graph> <out dir> [--strides I=S0,S1,...] [--like FILE [--node K]]`, or `<model.hbm> <graph> --against FILE...` | writes the task descriptors (and SPU tables) bpurt builds, with made-up addresses, without a BPU; or compares them byte for byte with descriptors captured from another runtime. Also checks that a descriptor patched in place equals one built directly |

**The kernel pack of `bpurt::ops`.** The board cannot compile, so `ops/gemm_<march>.hbm` is made on an
x86 host with the vendor's OpenExplorer toolchain (hbdk4), and then timed on a board:

```bash
# on the convert host, inside the OpenExplorer container
python3 tools/ops/gen_gemm.py out nash-m            # writes out/gemm_nashm.hbm and out/gemm_nashm.json
# on an RDK S100P, in performance mode, with nothing else on the BPU
python3 tools/ops/time_pack.py out/gemm_nashm.json  # each tile's median into the manifest's "ms"
```

The same toolchain release makes the same bytes; the manifest records its sha256. The generator
refuses a tile that puts a node off the tensor engine or whose tensors are not plain row-major, and
`bpurt_ops_test check` must pass with the new pack before it is committed. Leave out tile shapes
whose time falls off a cliff (a tile that needs much more scratch than its neighbours spills to DDR;
`bpurt-run info` shows the scratch). There is no nash-p pack: the S600's tensor engine does not keep
int32 sums exact.

**`tests/test_python.py`** — the Python package:

```bash
BPURT_TEST_MODELS="a.hbm b.hbm" PYTHONPATH=build/python pytest -q tests/test_python.py
```

`BPURT_TEST_MODELS` lists small models; tests that need one skip without it. With
`BPURT_REF_PYTHON` naming a Python that has the vendor's `hbm_runtime`, every output is also compared,
element for element, with what the vendor runtime gives.

## The acceptance line: bit-identical to libdnn

bpurt has one acceptance line: **every output is the bytes libdnn gives**, for the same file, the same
inputs and the same CPU kernels. Not "close", not "the same top-1": the same bytes.

- Compare valid elements only. Where an output has row padding, the BPU writes whatever it writes
  there, differently from run to run; the comparison programs skip it.
- Graphs with f32 MatMul CPU nodes compare with `MatMulKernel::Stock` against libdnn as it is, or with
  `--plugin` (`BPURT_PLUGIN`) against libdnn with BLLM's CPU plugin, whose MatMul is `Fused`.
- Image inputs compare at several stride layouts (`BPURT_STRIDES`), and the outputs must not depend on
  the layout.
- A soak must leave every output equal to the first run's, and the BPU memory and tasks bpurt holds
  unchanged.
- A change that moves any output byte is a bug, unless it fixes a case where bpurt differed. Say in the
  commit message which models were compared, on which board, and the result ("the 77-file regression
  stays bit-identical").

Timing claims follow the same discipline: run both engines on the same board, each in its own process,
in turn, under the lock, and report min or median of back-to-back runs.

## Refuse what is not understood

The `.hbm` format has no published schema; bpurt reads it from field numbers worked out across many
files, and builds descriptors in the byte layout the vendor runtime produces. That only stays correct if
bpurt **never guesses**:

- Accept only what has been seen and checked against the vendor runtime. Anything else — an unknown
  field, an unexpected value, a layout or attribute a kernel was not compared on — is refused at load,
  with a reason in `GraphInfo::unsupported` that says what was found.
- To accept something new, compare with the vendor runtime first: the descriptors (and SPU tables) with
  `bpurt_desc_dump --like` / `--against` against ones captured from it, the outputs with
  `bpurt_compare`. Write down in a comment what was observed and on which files.
- Where the vendor's code would read or write out of bounds, throw `Error` rather than reproduce it.
  Where the vendor runtime is laxer than is safe (it accepts a batch stride smaller than the plane spans),
  be stricter, and say so in the header.
- There is no fallback to the vendor's kernels inside bpurt. A program that wants one (BCDL and BLLM do)
  falls back per file, on libdnn; `BPURT_REFUSE` lets it test that.

## CPU kernels stay bit-exact

The CPU kernels reproduce the vendor's kernels bit for bit, which constrains how they may be written:

- **`-ffp-contract=off`.** `src/cpu_kernels.cc`, `src/cpu_nn.cc` and `src/cpu_sort.cc` are compiled
  with it (see `CMakeLists.txt`): a fused multiply-add rounds once where the vendor's kernels round
  twice, and would change the last bit. Do not remove it, and do not move kernel code into a file
  compiled without it.
  `cpu_nn.cc` also has `-march=armv8.2-a+fp16+dotprod` for the f16 conversions and int8 dot products of
  the boards' Cortex-A78AE.
- **Vectorise across outputs, never within one sum.** Each lane computes one output and sees its terms
  in the vendor's order; reordering a sum changes its rounding.
- **Write the formula down.** The table at the top of `src/cpu_kernels.h` states what each kernel
  computes, exactly (order of summation, rounding, saturation, NaN handling). A new kernel adds its line.
- **Find the formula by experiment.** Call the vendor's kernel directly on inputs built to tell the
  candidates apart — exact ties and their neighbours, saturation, overflow, inf and NaN, sums whose value
  depends on the order — and add those cases to `tests/kernels_vs_stock.cc`, with the layouts models hand
  the operator (padded rows, padded constants, per-channel scales). Cases the kernel must refuse are
  checked to be refused.
- **Accept only what was compared.** `makeCpuKernel()` returns no kernel, with the reason, for any type,
  layout or attribute outside what the tests cover; the graph is then refused.
- **The `Fused` MatMul is shared.** `src/cpu/matmul.h` is the same code as BLLM's CPU plugin for the
  vendor runtime, so that BLLM computes the same tokens on both runtimes; a change there is made in both.

## Working safely on the board

- **Never find free BPU memory by allocating until an allocation fails.** That makes other processes'
  allocations fail meanwhile, and ION's error path for a failed multi-region allocation can crash the
  kernel. Read it instead: `bputop`, `bpurt::bpuMemory()`.
- **Check before loading a large model** that it fits with room to spare, as `board_test.sh` does
  (`bpurt_compare --fits`, 1 GiB of headroom), and do not load two large models at once.
- **Time under the lock** (`flock "$BPURT_LOCK" ...`) so that cooperating programs stay off the BPU
  meanwhile; `board_test.sh` does this for its timing runs and memory probes.
- **Let processes exit normally.** bpurt releases everything it holds at exit; a process killed by a
  signal leaves that to the driver. In long-running tests, turn `SIGTERM` into a normal exit.
- **Read only the sysfs attributes `status.h` uses.** They read a counter under the driver's lock; the
  ones that walk the driver's task or user lists, query the firmware or wake the BPU are left alone, and
  new code should leave them alone too.

## Coding conventions

- **Language** — C++17. Headers `.h`, implementations `.cc`. Namespace `bpurt`; internals in
  `bpurt::detail`.
- **Errors** — throw `bpurt::Error` with a message that names what failed and why (the node, the
  tensor, the value found). No return codes, no silent fallbacks.
- **Vendor code** — libbpurt uses libbpu through its public header `hb_bpu.h` and nothing else from
  the vendor. `dnn_compat.h` needs the hbDNN header for a struct layout only and links nothing;
  `status.h` and its code depend on the C++ standard library alone, so `bputop` builds without any
  hobot library. Keep it that way.
- **One copy per process** — bpurt is a shared library because it holds process-wide state (the core
  handle, the allocation registry, the multi-core turn); do not add a static build of it.
- **Headers state their rules** — each public header opens with a comment saying what holds and what
  is refused. When behaviour changes, change that comment, `docs/CPP_API.md` and `docs/API.md` (and
  their `.zh.md` versions) with it.
- **Python** — the names follow C++ one for one (snake_case); calls that wait for the BPU release the
  GIL; Python callables run on stream threads only with the GIL held.
- **Comments** say why, and what was measured or observed where it matters.
- **Style** — match the surrounding code (naming, comment density, structure).

## Commits and changelog

Look at `git log` for the style:

- **The subject says what the change is**, often as "the thing: what it does" —
  `Graph::reset(): take a graph back into use after a run failed on the BPU`,
  `BPURT_REFUSE: refuse the files it lists, to test fallbacks` — or as a plain statement —
  `The build tree's Python package follows edits to bpurt/__init__.py`. No type prefixes.
- **The body is prose**: what was wrong or missing, what changed, and how it was checked — which
  board, which models, what was compared, and the numbers (before → after). Wrap it at about 95
  columns.
- **Release commits** are titled `bpurt X.Y.Z` and say what an upgrade requires (a rebuild when the
  ABI changed).
- Commit messages are published with the code: no local paths, machine names or private references.

User-visible changes go under `[Unreleased]` in [`CHANGELOG.md`](CHANGELOG.md) and, in the same
commit, in [`CHANGELOG.zh.md`](CHANGELOG.zh.md). The project follows
[Keep a Changelog](https://keepachangelog.com/) and [Semantic Versioning](https://semver.org/). The
version's source of truth is `project(bpurt ... VERSION ...)` in `CMakeLists.txt`; `bpurt/version.h`
and the soname (major.minor) follow from it. A change to a public struct or class layout changes the
ABI: bump the minor version.

## Pull requests

Before opening one:

1. The relevant board tests pass — `tests/board_test.sh` bit-identical over the models your change
   touches, and the program that covers the area (streams, cores, reset, OpenCV, kernels, Python).
2. New behaviour is covered by a test.
3. `CHANGELOG.md` and `CHANGELOG.zh.md` note any user-visible change; the API references follow API
   changes.
4. The diff is focused; unrelated cleanups go in their own PR.

In the description, say what changed and why, which board it was checked on (S100 / S100P / S600 and
the software version), which models were compared, and before/after numbers for anything performance
related (min or median of back-to-back runs, under the lock).

## Reporting bugs

Open an issue with:

- the board and its software version (e.g. S100P, sw 4.0.5), and bpurt's version
  (`bpurt.__version__` or `bpurt::version()`) and how you got it (conda package or source commit);
- the output of `bpurt-run info model.hbm` for the model involved, and where the model came from;
- a minimal reproduction (a command or a short program) and the full error;
- for a result that differs from the vendor runtime, the `bpurt_compare` output; for a hang or a
  timeout, what else was using the BPU at the time (`bputop --once`).

## Scope: what belongs here

bpurt runs compiled `.hbm` files on the BPU through libbpu: reading the file, building the tasks,
running them, the CPU nodes between them, the memory they use, streams, and the tools that watch and
time them. In scope: support for more of what model files carry, CPU kernels for more operators, more
boards, and anything that makes running faster or safer while keeping the outputs bit-identical.

Out of scope: model conversion (ONNX → `.hbm`, calibration) — done offline with the vendor's
OpenExplorer toolchain; task-level pre- and post-processing — [BCDL](https://github.com/ruisv/bcdl);
LLM sessions, sampling and serving — [BLLM](https://github.com/ruisv/bllm); and the driver itself.
