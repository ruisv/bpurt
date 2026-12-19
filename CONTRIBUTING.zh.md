# 参与贡献 bpurt

[English](CONTRIBUTING.md) | **简体中文**

感谢你对 bpurt 的关注 —— 欢迎任何形式的贡献：bug 报告、修复、为 bpurt 现在拒绝的算子写 CPU 核、支持模型
文件里 bpurt 还不认识的东西、测试，或是文档改进。本指南介绍如何构建、测试和提交改动，以及让 bpurt 的输出
与厂商运行时逐位相同的那些规则。

提交贡献即表示你同意你的贡献以本项目的 [Apache License 2.0](LICENSE) 授权。

## 目录

- [唯一的硬约束：在板上构建和测试](#唯一的硬约束在板上构建和测试)
- [项目结构](#项目结构)
- [构建](#构建)
- [测试](#测试)
- [验收线：与 libdnn 逐位相同](#验收线与-libdnn-逐位相同)
- [不认识的就拒绝](#不认识的就拒绝)
- [CPU 核必须逐位精确](#cpu-核必须逐位精确)
- [在板上安全地工作](#在板上安全地工作)
- [编码约定](#编码约定)
- [提交与更新日志](#提交与更新日志)
- [发起 Pull Request](#发起-pull-request)
- [报告 bug](#报告-bug)
- [范围：哪些东西属于本仓](#范围哪些东西属于本仓)

## 唯一的硬约束：在板上构建和测试

bpurt 调用板子系统镜像里的 BPU 驱动库 libbpu（`/usr/hobot`），它的测试拿它与厂商运行时 libdnn 对比，而
libdnn 也只在板上有。因此：

- **库、工具、测试和 Python 包都在 RDK S100 / S100P / S600 板上构建和运行**（aarch64、Ubuntu 22.04、
  GCC 11、CMake ≥ 3.22）。
- **在哪儿编辑都行，构建不行。** 不在板上时 CMake 找不到 libbpu，只构建 `bputop`，并给出一条警告。

典型的工作循环是"在工作站上编辑，把代码树拷到板上，在板上构建和测试"。板上一个装了 CMake、Ninja、
nanobind、numpy、pytest 和 OpenCV 的 conda 环境，能构建并运行除 `bpurt_kernels_vs_stock` 以外的所有目标；
那个还需要厂商的 CPU 核头文件（见[构建](#构建)）。

## 项目结构

```
include/bpurt/   公共头文件
  runtime.h        模型、图、缓冲：加载文件、绑定内存、运行
  stream.h         流和事件；device()
  status.h         从 /proc 和 sysfs 读 BPU 内存和负载（只用标准库）
  trace.h          时间线
  opencv.h         BPU 内存里的 cv::Mat（只有头文件）
  ops.h            张量引擎上的 int8 矩阵乘（bpurt::ops）
  dnn_compat.h     由 TensorInfo 填 hbDNNTensorProperties（只有头文件）
src/
  hbm_file.*       .hbm 读取（ELF + FlatBuffers；字段编号是从许多文件里摸清的）
  descriptor.*     libbpu 任务描述符，与厂商运行时生成的逐字节相同
  bpu.*            libbpu 调用，以及 bpurt 持有的一切资源的登记（退出时释放）
  model.cc         加载、重定位、图的执行计划、拒绝
  graph.cc         绑定、运行、submit/wait、reset、选核
  image.*          运行时给行距的输入（NV12 平面）
  spu.cc           调用 SPU 代码的节点
  cpu_kernels.*    CPU 核（用 -ffp-contract=off 编译）；cpu_kernels.h 里有公式表
  cpu_nn.cc        LayerNorm、Linear、分块量化、MatMul（Stock）
  cpu_sort.cc      Sort：含 NaN 的行按厂商的两种排序算法一步一步地排
  cpu_nodes.*      CPU 节点如何在执行计划里变成核
  cpu/             MatMul 核和工作线程池
  stream.cc        流、事件、device()
  trace.cc         时间线的写出
  status.cc        bpuMemory()、bpuStatus()
  ops_gemm.cc      bpurt::ops：核包、CPU / BPU 的选择、tile 流水线
  ops_cpu.cc       bpurt::ops 的 CPU 部分：int8 点积核，以及 tile 前后的拷贝
python/          bpurt_py.cc（nanobind）、bpurt/__init__.py（numpy 辅助函数）、bpurt/ops.py
tools/           bpurt_run.cc（bpurt-run）、bputop.cc；ops/：核包的生成和计时脚本
ops/             bpurt::ops 的核包（gemm_nashm.hbm 及其清单），安装到 share/bpurt/ops
tests/           板上测试（见下）
cmake/           包配置、pkg-config 和 version.h 模板；FindHobot（只给测试用）
docs/            API.md、CPP_API.md（及 .zh.md）：Python 和 C++ 参考
```

## 构建

在板上：

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

这会构建 `libbpurt.so`、`bpurt-run`、`bputop`、测试程序，以及 `build/python` 里的 Python 包
（`PYTHONPATH=build/python`）。

| 选项 | 默认 | 作用 |
|---|---|---|
| `BPURT_BPU_ROOT` | `/usr/hobot` | `include/hb_bpu.h` 和 `lib/libbpu.so` 所在的目录 |
| `BPURT_BUILD_TESTS` | `ON` | 板上测试程序 |
| `BPURT_BUILD_PYTHON` | `ON` | Python 包（需要带 nanobind 的 Python） |
| `BPURT_BUILD_BPUTOP` | `ON` | `bputop` |
| `BPURT_HBTL_INCLUDE_DIR` | 空 | 厂商的 CPU 核头文件（`ude/`、`hbtl/`），`bpurt_kernels_vs_stock` 用 |

有些测试只在找到它所需的东西时才构建：`bpurt_compare` 需要厂商运行时（libdnn、libhbucp、libhbrt4 及其
头文件，在 `/usr/include/hobot` 和 `/usr/hobot/lib` 下找）；`bpurt_opencv_test` 需要 OpenCV（也会在
`$CONDA_PREFIX` 里找）；`bpurt_kernels_vs_stock` 需要厂商的 CPU 核头文件，板子的系统镜像里没有 —— 它们在
OpenExplorer 工具链里（`hbdk4_runtime_aarch64_unknown_linux_gnu_nash` wheel），解开后配置时加
`-DBPURT_HBTL_INCLUDE_DIR=<.../include>`。

## 测试

全部在板上跑。跑哪些取决于你改了什么；凡是碰到加载、描述符、运行或某个 CPU 核的改动，都要对它影响到的
模型跑 `tests/board_test.sh`。

**`bpurt_compare`**（`tests/compare.cc`）—— bpurt 对 libdnn。

```bash
build/bpurt_compare <model.hbm> <graph>[,<graph>...] [mode] [options]
```

| 模式 | 做什么 |
|---|---|
| `--check`（默认） | 每张图用固定种子的输入跑一次；每个输出逐字节比较 |
| `--pingpong K` | 每张图 K 步，每步把输出喂回形状相同的输入（decode 传递缓存的方式）；每一步都比较 |
| `--chain` | 先图 1，再图 2 读图 1 的输出（共用缓冲），再图 1；三次都比较 |
| `--time N` | 一个引擎里每张图背靠背跑 N 次（`--engine own` 或 `dnn`） |
| `--soak N` | 只跑 bpurt：每张图 N 次，每个输出与第一次比较；持有的 BPU 内存和任务、内核为进程统计的 dma-buf 内存，前后比较 |
| `--prio <short.hbm> <graph> [--secs S]` | 一张长图以最低优先级循环跑；测一张短图在最低和最高优先级下的延迟 |
| `--leak` | 只跑 bpurt：带着全部已加载的东西退出，把释放留给退出处理函数 |
| `--fail` | 只跑 bpurt：故意让加载和运行失败（文件缺失或截断、图名不存在、由测试钩子让分配失败）；之后什么都不能残留，图还要能逐位一致地运行 |
| `--fits N` | 能同时分配 N 块模型加载所需大小的内存再加 1 GiB 时以 0 退出（加载大模型前的检查；在锁下运行） |
| `--bad-strides` | 对图像输入：违反规则的行距、对所设行距来说太小的缓冲都必须被拒绝，并保持图原样 |
| `--wrap-regions [MiB]` | 只测我们的，图不能有图像输入：第一张图的输入输出放进一块比最大的 ION 区域还大的 UCP 缓冲（由几个区域拼成），分别放在开头、中间和末尾；输出必须与用图自己的缓冲跑的结果相同。这样的缓冲走 ION 的 scatter-gather 路径，这条路径以前让内核崩溃过：要用 root、在空闲的板子上专门去跑，没有任何脚本会跑它。在 S100P 上跑过一次（5184 MiB，跨两个区域）：输出逐位相同，但释放缓冲时驱动打出 "Failed to unmap previous"，这行日志在那块板子上出现过之后内核崩溃过；跑完要重启板子 |
| `--info` | 描述各张图 |

选项：`--engine both|own|dnn`、`--separate`（libdnn 在子进程里跑，用于大到不能装两份的模型）、
`--plugin PATH`（给 libdnn 的 CPU 核插件，如 BLLM 的 `libbllm_cpu_ops.so`；这时我们这边带 MatMul 节点的图
用 `MatMulKernel::Fused`，即插件的核）、`--desc`（文件描述对 `hbDNNGetHBMDesc`）、`--threads N`、
`--core N`、`--seed S`、`--tmp DIR`、`--hold`、`--dnn-prio P`、`--one-block-max MB`、`--image-check`、
`--strides SPEC`、`--one-buffer`、`--wrap` / `--wrap-plain`（输入输出放在 UCP 内存里、经 `Buffer::wrap`
使用）、`--async`（这里 `submit()`，另一个线程 `wait()`）。完整说明在 `tests/compare.cc` 开头。每个比较都
逐位相同时退出状态为 0，否则为 1。

**`tests/board_test.sh`** —— 对一批模型跑 `bpurt_compare`：

```bash
tests/board_test.sh "model.hbm:graph[,graph2]" ...
```

对每个模型：检查空闲 BPU 内存放不放得下；每张列出的图的每个输出对 libdnn 比较（设了 `BPURT_STRIDES` 时
每种图像布局一次，所有布局的输出必须相同）；两张图时做 chain；喂回测试；两个引擎各在自己的进程里轮流
计时；长时间运行；带着全部已加载的东西退出；设了 `BPURT_FAIL=1` 时还有失败路径。

| 变量 | 默认 | 含义 |
|---|---|---|
| `BPURT_BUILD` | `build` | 放 `bpurt_compare` 的构建目录 |
| `BPURT_PLUGIN` | — | 给 libdnn 的 CPU 核插件，带 MatMul 节点的图要它才能逐位对上 |
| `BPURT_CORE` | 0 | 编给单核的图在哪个核上跑 |
| `BPURT_LOCK` | `/tmp/bpu-timing.lock` | 计时和内存探测持有的锁文件 |
| `BPURT_TMP` | `$TMPDIR` 或 `/tmp` | 参照输出写到哪里 |
| `BPURT_SEPARATE` | 超过 1 GiB 的文件为 1 | 1：libdnn 在子进程里跑，大模型不会同时装两份 |
| `BPURT_PINGPONG` | 3 | 喂回测试的步数（0 跳过） |
| `BPURT_TIME` | 30 | 每个引擎每轮计时的次数（0 跳过） |
| `BPURT_SOAK` | 200 | 每张图长时间运行的次数（0 跳过） |
| `BPURT_FAIL` | 0 | 1：还要制造加载和运行失败 |
| `BPURT_STRIDES` | — | 图像输入的布局，空格分隔的 `--strides` 规格，如 `"640 672 768,704 4096"` |

最后一行要么是 `all bit-identical, all checks passed` 且退出状态为 0，要么不是。

**其他程序**

| 程序 | 用法 | 检查什么 |
|---|---|---|
| `bpurt_stream_test` | `<model.hbm> [graph] [--frames N]` | 每次启动的每个输出都等于普通 `run()` 的结果；启动按顺序、各用各的缓冲；两个流用不同 Scratch 时互相重叠且结果正确；事件挡住别的流；host 函数在流的线程里按顺序执行；失败会粘住并只报告一次 |
| `bpurt_anycore_test` | `<model.hbm> [graph] [--runs N]` | 2 × 核数个 `kAnyCore` 图，各有自己的 Scratch，在各自的线程里同时跑 N 次；每个输出都与 0 号核上的参照逐位相同；多核时每个核都用到 |
| `bpurt_turn_test` | `<a.hbm> <b.hbm> [--secs S] [--timeout MS]` | 两个文件各取第一张图（都编给多个核），各配一个 Scratch，在两个线程里循环跑：先都用优先级 0，再让 B 用 1 和 2；每个输出都与参照逐位相同，没有一次超时；打印每秒运行次数 |
| `bpurt_reset_test` | `<model.hbm> [graph] [--cycles N]` | 超时远小于图运行时间的一次运行失败，图变成 `broken()`；`reset()` 让它恢复，下一次运行与第一次的输出逐位相同；最后 BPU 内存和任务不变 |
| `bpurt_opencv_test` | `<带 NV12 输入的 model.hbm>` | `bpurt::cv::mat()` 建的 Mat 及其 ROI 能在所在 Buffer 里找到，内存随最后一个 Mat 释放；把分配器设为默认后 OpenCV 自己建的 Mat 也在 BPU 内存里；OpenCV 把图像转换进绑给图的 Mat，与拷贝像素的输出相同，Y 平面是更宽的帧里的 ROI 时也一样 |
| `bpurt_kernels_vs_stock` | `[--time]` | 每个 CPU 核与厂商自己的核在同样的张量上对比，填充区也一样；必须拒绝的情形确实被拒绝；越界的索引抛出异常。`--time` 附上每个的时间（3 次取最小；不在锁下，仅供参考） |
| `bpurt_ops_test` | `check`、`time M K N [n [threads]]` 或 `sweep [threads]`；在构建目录里跑时设 `BPURT_OPS_DIR=ops` | `check`：`gemmS8S32` 在 CPU 和 BPU 上分别与 int64 参照比较（全部元素，最大的几例抽查 516 个）：随机值、±128 极值、不在 tile 网格上的尺寸、带填充的未对齐行、K 切成多段、K 为 131071 及更大（两种设备回绕得一样）；C 的 M × N 窗口以外一个字节都不写；错误参数抛异常；没有核包时 `Device::Bpu` 抛异常。有任何不同就以 1 退出。`time` / `sweep`：两种设备上的中位数和估计值（JSON 行） |
| `bpurt_desc_dump` | `<model.hbm> <graph> <out dir> [--strides I=S0,S1,...] [--like FILE [--node K]]`，或 `<model.hbm> <graph> --against FILE...` | 不需要 BPU，用虚构的地址写出 bpurt 生成的任务描述符（及 SPU 表）；或与从另一个运行时抓到的描述符逐字节比较。还检查原地修改出来的描述符与直接生成的相同 |

**`bpurt::ops` 的核包。** 板上不能编译，所以 `ops/gemm_<march>.hbm` 在装有厂商 OpenExplorer 工具链（hbdk4）
的 x86 机器上生成，再到板上计时：

```bash
# 在转换机上，OpenExplorer 容器里
python3 tools/ops/gen_gemm.py out nash-m            # 写出 out/gemm_nashm.hbm 和 out/gemm_nashm.json
# 在 RDK S100P 上，性能模式，BPU 上没有别的任务
python3 tools/ops/time_pack.py out/gemm_nashm.json  # 把每个 tile 的中位数写进清单的 "ms"
```

同一版工具链生成的文件逐字节相同，清单里记着它的 sha256。生成器拒绝把节点放到张量引擎以外的 tile，以及
张量不是普通行主序的 tile；新核包提交前 `bpurt_ops_test check` 必须通过。耗时陡增的 tile 形状不要收（比相邻
形状多要很多 scratch 的 tile 会溢出到 DDR；`bpurt-run info` 能看到 scratch）。没有 nash-p 的核包：S600 的
张量引擎保不住 int32 和的精确。

**`tests/test_python.py`** —— Python 包：

```bash
BPURT_TEST_MODELS="a.hbm b.hbm" PYTHONPATH=build/python pytest -q tests/test_python.py
```

`BPURT_TEST_MODELS` 列出一些小模型；需要模型的测试在没设时跳过。`BPURT_REF_PYTHON` 指向一个带厂商
`hbm_runtime` 的 Python 时，每个输出还会与厂商运行时的结果逐元素比较。

## 验收线：与 libdnn 逐位相同

bpurt 只有一条验收线：**每个输出都是 libdnn 给出的那些字节**，前提是同一个文件、同样的输入、同样的 CPU
核。不是"很接近"，也不是"top-1 一样"：是同样的字节。

- 只比较有效元素。输出有行填充时，BPU 往填充区写什么、每次写的都不一样；比较程序会跳过它。
- 带 f32 MatMul CPU 节点的图，用 `MatMulKernel::Stock` 对原样的 libdnn 比，或者加 `--plugin`
  （`BPURT_PLUGIN`）对装了 BLLM CPU 插件的 libdnn 比，那个插件的 MatMul 就是 `Fused`。
- 图像输入要在几种行距布局下比较（`BPURT_STRIDES`），输出不能随布局变化。
- 长时间运行之后，每个输出都要等于第一次的，bpurt 持有的 BPU 内存和任务要不变。
- 让任何一个输出字节变了的改动都是 bug，除非它修的正是 bpurt 原来不一致的地方。在提交信息里写明比较了
  哪些模型、在哪块板上、结果如何（"77 个文件的回归集仍然逐位相同"）。

计时也一样讲究：两个引擎在同一块板上、各在自己的进程里、轮流、在锁下跑，报告背靠背运行的最小值或中位数。

## 不认识的就拒绝

`.hbm` 格式没有公开的 schema；bpurt 按从许多文件里摸清的字段编号读它，并按厂商运行时的字节布局生成描述符。
只有 bpurt **从不猜**，这件事才能一直对：

- 只接受见过、并与厂商运行时对照过的东西。其余的 —— 不认识的字段、意料之外的值、某个核没对照过的布局或
  属性 —— 都在加载时拒绝，并在 `GraphInfo::unsupported` 里写明发现了什么。
- 要接受新东西，先与厂商运行时对照：描述符（及 SPU 表）用 `bpurt_desc_dump --like` / `--against` 与从它
  那里抓到的比，输出用 `bpurt_compare` 比。在注释里写下观察到了什么、在哪些文件上。
- 厂商的代码会越界读写的地方，抛 `Error`，而不是去复现它。厂商运行时比安全要求更宽松的地方（它接受比平面
  实际跨度小的 batch 行距），要更严格，并在头文件里说明。
- bpurt 内部不会退回厂商的核。想要退路的程序（BCDL 和 BLLM 就是）按文件退回 libdnn；`BPURT_REFUSE` 让它们
  可以测试这条路。

## CPU 核必须逐位精确

CPU 核要逐位复现厂商的核，这限制了它们的写法：

- **`-ffp-contract=off`。** `src/cpu_kernels.cc`、`src/cpu_nn.cc` 和 `src/cpu_sort.cc` 都用它编译（见
  `CMakeLists.txt`）：乘加融合只舍入一次，厂商的核舍入两次，会改变最后一位。不要去掉它，也不要把核的代码
  挪到不用它编译的文件里。
  `cpu_nn.cc` 另有 `-march=armv8.2-a+fp16+dotprod`，用板子 Cortex-A78AE 的 f16 转换和 int8 点积。
- **向量化只跨输出，绝不在一个求和内部。** 每个 lane 算一个输出，按厂商的顺序看到它的各项；改变求和顺序
  就会改变舍入。
- **把公式写下来。** `src/cpu_kernels.h` 开头的表准确写明每个核算的是什么（求和顺序、舍入、饱和、NaN 的
  处理）。新的核要加上自己那一行。
- **公式靠实验找。** 直接调用厂商的核，喂专门构造、能区分各种候选的输入 —— 正好在中点上的值及其邻居、饱和、
  溢出、inf 和 NaN、结果取决于相加顺序的求和 —— 并把这些用例加进 `tests/kernels_vs_stock.cc`，连同模型
  交给这个算子的那些布局（有填充的行、有填充的常量、每个通道一个 scale）。核必须拒绝的情形要检查确实被拒绝。
- **只接受对照过的。** 对测试没覆盖到的类型、布局或属性，`makeCpuKernel()` 不给核并说明原因；图随之被拒绝。
- **`Fused` MatMul 是共用的。** `src/cpu/matmul.h` 与 BLLM 给厂商运行时的 CPU 插件是同一份代码，这样 BLLM
  在两种运行时上算出同样的 token；改它要两边一起改。

## 在板上安全地工作

- **永远不要用"一直分配到失败"的办法找剩余 BPU 内存。** 那会让别的进程同时分配失败，而 ION 在跨区分配失败
  时的出错路径可能让内核崩溃。改成读：`bputop`、`bpurt::bpuMemory()`。
- **加载大模型前先检查** 放不放得下、还有余量，就像 `board_test.sh` 做的那样（`bpurt_compare --fits`，
  留 1 GiB 余量），也不要同时加载两个大模型。
- **在锁下计时**（`flock "$BPURT_LOCK" ...`），让遵守约定的程序这段时间不占 BPU；`board_test.sh` 的计时和
  内存探测都这样做。
- **让进程正常退出。** bpurt 在退出时释放它持有的一切；被信号杀掉的进程把这件事留给驱动。长时间运行的测试
  里，把 `SIGTERM` 变成正常退出。
- **只读 `status.h` 用到的那些 sysfs 属性。** 它们在驱动锁下读一个计数器；会遍历驱动的任务或用户列表、
  查询固件、或唤醒 BPU 的属性一概不碰，新代码也别碰。

## 编码约定

- **语言** —— C++17。头文件 `.h`，实现 `.cc`。命名空间 `bpurt`；内部实现在 `bpurt::detail`。
- **错误** —— 抛 `bpurt::Error`，消息里说清是什么失败了、为什么（哪个节点、哪个张量、发现的值是什么）。
  没有返回码，没有悄悄的退路。
- **厂商代码** —— libbpurt 只经 libbpu 的公开头文件 `hb_bpu.h` 使用它，不用厂商的任何别的东西。
  `dnn_compat.h` 只为结构体布局需要 hbDNN 头文件，不链接任何东西；`status.h` 及其代码只依赖 C++ 标准库，
  所以 `bputop` 不需要任何 hobot 库就能构建。保持这样。
- **每个进程一份** —— bpurt 持有进程级的状态（核句柄、分配登记、多核轮转），所以是共享库；不要给它加静态
  构建。
- **头文件写明规则** —— 每个公共头文件开头的注释说明什么成立、什么会被拒绝。行为变了，就同时改这段注释、
  `docs/CPP_API.md` 和 `docs/API.md`（以及它们的 `.zh.md` 版本）。
- **Python** —— 名字与 C++ 一一对应（snake_case）；等待 BPU 的调用释放 GIL；Python 函数只在持有 GIL 时在
  流的线程里运行。
- **注释** 写为什么，必要时写测到了什么、观察到了什么。
- **风格** —— 与周围代码保持一致（命名、注释密度、结构）。

## 提交与更新日志

照 `git log` 的风格来：

- **标题说清改动是什么**，常写成"对象：它做什么" ——
  `Graph::reset(): take a graph back into use after a run failed on the BPU`、
  `BPURT_REFUSE: refuse the files it lists, to test fallbacks` —— 或者一句陈述 ——
  `The build tree's Python package follows edits to bpurt/__init__.py`。不加类型前缀。
- **正文是成段的文字**：原来哪里不对或缺了什么，改了什么，怎么验证的 —— 哪块板、哪些模型、比较了什么，
  以及数字（之前 → 之后）。每行大约 95 列折行。
- **发版提交** 的标题是 `bpurt X.Y.Z`，并写明升级需要做什么（ABI 变了就要重新编译）。
- 提交信息随代码一起公开：不要有本地路径、机器名或私有的引用。

对用户可见的变更记在 [`CHANGELOG.md`](CHANGELOG.md) 的 `[Unreleased]` 下，并在同一个提交里记进
[`CHANGELOG.zh.md`](CHANGELOG.zh.md)。本项目遵循 [Keep a Changelog](https://keepachangelog.com/) 和
[Semantic Versioning](https://semver.org/)（语义化版本）。版本号的唯一真源是 `CMakeLists.txt` 里的
`project(bpurt ... VERSION ...)`；`bpurt/version.h` 和 soname（主.次）都由它而来。公共结构体或类的布局
变了，ABI 就变了：升次版本号。

## 发起 Pull Request

发起之前，确认：

1. 相关的板上测试通过 —— 对改动影响到的模型跑 `tests/board_test.sh` 逐位相同，再加上覆盖这块的程序（流、
   多核、reset、OpenCV、CPU 核、Python）。
2. 新的行为有测试覆盖。
3. `CHANGELOG.md` 和 `CHANGELOG.zh.md` 记下了对用户可见的变更；API 变了，API 参考也跟着改。
4. diff 保持聚焦；无关的清理另开 PR。

在描述里写清改了什么、为什么，在哪块板上验证的（S100 / S100P / S600，软件版本多少），比较了哪些模型；凡是
和性能相关的，附上改动前后的数字（背靠背运行的最小值或中位数，在锁下测）。

## 报告 bug

提 issue 时请附上：

- 板子和软件版本（例如 S100P，sw 4.0.5），bpurt 的版本（`bpurt.__version__` 或 `bpurt::version()`）以及
  获取方式（conda 包，或源码的 commit）；
- 相关模型的 `bpurt-run info model.hbm` 输出，以及模型从哪里来；
- 一个最小复现（命令或短程序）和完整的报错；
- 如果结果与厂商运行时不同，附上 `bpurt_compare` 的输出；如果是卡住或超时，附上当时还有什么在用 BPU
  （`bputop --once`）。

## 范围：哪些东西属于本仓

bpurt 经 libbpu 在 BPU 上运行编译好的 `.hbm` 文件：读文件、生成任务、运行它们、它们之间的 CPU 节点、它们用的
内存、流，以及观察和计时它们的工具。在范围内的：支持模型文件里更多的东西、更多算子的 CPU 核、更多板子，以及
任何在保持输出逐位相同的前提下让运行更快或更安全的改动。

不在范围内的：模型转换（ONNX → `.hbm`、校准）—— 用厂商的 OpenExplorer 工具链离线完成；任务层面的前处理和
后处理 —— [BCDL](https://github.com/ruisv/bcdl)；LLM 会话、采样和服务 —— [BLLM](https://github.com/ruisv/bllm)；
以及驱动本身。
