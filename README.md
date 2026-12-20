# bpurt — RDK BPU 图运行时：只经 libbpu 运行 `.hbm`

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![C++](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)](CMakeLists.txt)
[![Python](https://img.shields.io/badge/python-3.9%E2%80%933.14-3776AB.svg)](python/)
[![Platform](https://img.shields.io/badge/platform-RDK%20S100%20%2F%20S100P%20%2F%20S600%20(aarch64)-0A7BBB.svg)](#运行环境要求)
[![Version](https://img.shields.io/badge/version-0.3.0-informational.svg)](CHANGELOG.zh.md)

[English](README.en.md) | **简体中文**

> ### 在 RDK S100 / S100P / S600 上运行编译好的 BPU 模型，输出与官方运行时逐位相同。
> 模型文件自己解析，BPU 任务自己生成，CPU 节点自己算，只经过板子自带的驱动库 libbpu。
> **同样的 `.hbm`，同样的输出字节；CPU 节点更快，BPU 内存更省。**

```python
import bpurt

m = bpurt.Model.open("model.hbm")
g = bpurt.Graph(m)                 # 文件里的第一张图，或 Graph(m, "名字")
outs = g(x)                        # numpy 数组按输入顺序给：拷入、运行、拷出
print(g.last_run)                  # total_ms、bpu_ms、cpu_ms、core ……
```

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge bpurt
```

板上装完即可运行 —— 不用编译，也不用另装 SDK：bpurt 只用板子系统镜像自带的 libbpu。

**导航：**
[为什么用](#为什么用-bpurt) ·
[与官方运行时的关系](#与官方运行时的关系) ·
[架构](#架构) ·
[快速上手](#快速上手) ·
[用法](#用法) ·
[支持范围](#支持范围) ·
[性能基准](#性能基准) ·
[文档](#文档) ·
[从源码构建](#从源码构建) ·
[测试](#测试) ·
[参与贡献](#参与贡献)

## 为什么用 bpurt

官方运行时跑一个 `.hbm` 要经过三层厂商的二进制库：libdnn（hbDNN 接口）、libhbrt4（解析文件、
组织图）和 libhbtl（CPU 算子），最后才到驱动库 libbpu。bpurt 把前三层换成自己的开源代码，
只留 libbpu 的公开头文件。验收线只有一条：每个输出都与 libdnn 给的逐字节相同。

- **逐位一致，可以验证** —— 参照是厂商运行时 libdnn。S100P 上 77 个文件的回归集，每张图的每个
  输出都逐字节相同；这块板上厂商运行时能跑的模型文件，bpurt 都能跑（nash-p 文件要 S600）。比较程序
  都在仓库里（见[测试](#测试)）。
- **CPU 节点快得多** —— 编译器留在 CPU 上的节点用 bpurt 自己的 NEON 核算，结果与厂商的核逐位
  相同。厂商的 LayerNorm、Linear、分块量化 MatMul 是标量参考实现，bpurt 的快 6–16 倍：一个带
  InstanceNorm 的 OSNet 整模型 80.9 → 8.4 ms，SigLIP 变体快 2.3–2.4 倍（f16 Linear 在 CPU 上的快 15 倍）。
- **BPU 内存更省** —— 整个文件只拷进 BPU 内存一次，同一文件里的各张图（LLM 的 decode 与
  prefill）共用权重。S600 上经 BLLM 跑 Qwen3.5-4B，BPU 内存 17711 → 13476 MiB（−24%）。
- **类 CUDA 的编程模型** —— Buffer、Model、Graph、Stream、Event；`submit()` / `wait()` 让 BPU 跑着
  的时候 CPU 去准备下一帧；S600 的 4 个核像多块 GPU 一样每核一张图、一个流，或者交给 `kAnyCore`
  自动分摊。
- **零拷贝** —— 解码器、相机的帧（厂商 hb_mem 分配器的内存）用 `Buffer::wrap()` 直接绑给图；
  `cv::Mat` 和 numpy 数组可以就放在 BPU 内存里，OpenCV 原地写，图原地读。
- **一个小 BLAS** —— `bpurt::ops` 在张量引擎上做任意尺寸的 int8 矩阵乘，结果是精确的 int32 和：
  2048³ 用 2.3 ms，是 6 个核上 CPU 核的 10.7 倍、numpy float32 矩阵乘的 41 倍；从 512³ 起 BPU 就更快。板上不能编译，所以用的是离线编好、随包安装的一包 tile 图。
- **工具齐全** —— `bpurt-run` 看模型、测延迟和吞吐；`bputop` 看 BPU 负载、内存和占用它的进程；
  `BPURT_TRACE` 记录时间线，在 Perfetto 里看。
- **不猜** —— 不认识的东西在加载时拒绝，并说明原因；`Model::describe()` 不加载文件就能告诉你每张
  图能不能跑。BCDL、BLLM 据此把个别文件退回厂商运行时。
- **与 libdnn 共存** —— 同一个进程里两者都能正常工作。

## 与官方运行时的关系

bpurt 替换的是厂商运行时的上三层，不替换驱动：BPU 任务仍由板子自带的 libbpu 提交，模型仍是
厂商工具链（`hb_compile`、厂商 LLM 工具链）编出的 `.hbm`，不用重新转换。官方运行时是 bpurt 的
参照，也是上层程序的退路。

| | 官方运行时（libdnn / hbDNN） | bpurt |
|---|---|---|
| 组成 | libdnn → libhbrt4 + libhbtl → libbpu，厂商的二进制库 | 自己的 C++17 开源代码 → libbpu（只用它的公开头文件） |
| 模型文件 | `hb_compile` 和厂商 LLM 工具链编出的 `.hbm` | 同样的文件，不用重新转换 |
| 输出 | 参照 | 与参照逐字节相同 |
| CPU 节点 | 厂商的核；LayerNorm、Linear、分块量化 MatMul 是标量参考实现 | 自己的 NEON 核，逐位相同；这几种快 6–16 倍 |
| 接口 | C API（`hbDNNInferV2` + hbUCP 任务） | C++17 RAII 类 + Python 包（numpy 视图） |
| 异步 | 提交、等待 UCP 任务 | `submit()` / `wait()`；类 CUDA 的流和事件 |
| S600 多核 | 运行前绑核；"任意核"由 UCP 选 | `GraphOptions::core` 指定，或 `kAnyCore` 每次选本进程最闲的核 |
| S600 片上 L2 内存（L2M） | 启动前要手动设 `HB_DNN_USER_DEFINED_L2M_SIZES` 按核切分，进程结束前一直占着 | 图需要时从 SRAM 堆取，排布与官方相同，用它的最后一张图释放时归还；不用设环境变量 |
| 工具 | `hrt_model_exec` | `bpurt-run`、`bputop`、Perfetto 时间线 |
| 不认识的文件 | — | 加载时拒绝并给出原因 |

一句话：**官方运行时是参照和退路；bpurt 跑同样的文件、给出同样的字节，只依赖驱动库。**

[BCDL](https://github.com/ruisv/bcdl)（视觉 + 语音）和 [BLLM](https://github.com/ruisv/bllm)
（LLM / VLM）默认用 bpurt 跑模型，bpurt 拒绝的文件退回 libdnn。一个进程只映射一份 libbpurt，所以
两者可以在同一个进程里共用它。

## 架构

```
              你的程序 · BCDL · BLLM（C++ / Python）
                              ↓
   ┌──────────────────────────────────────────────────────┐
   │  bpurt（libbpurt.so，每个进程一份）                  │
   │  Model · Graph · Buffer · Scratch · Stream · Event   │
   │  .hbm 解析 · 任务描述符 · CPU 核 · SPU 调用 · 时间线 │
   └──────────────────────────────────────────────────────┘
                              ↓
        libbpu —— 板子自带的用户态 BPU 驱动库（/usr/hobot/lib）
                              ↓
              BPU "Nash"（含 SPU：BPU 里的 RISC-V 核）
```

厂商的路径是 libdnn → libhbrt4 / libhbtl → libbpu。bpurt 从不创建 libhbrt4 实例，所以能和 libdnn
待在同一个进程里。一次运行分三步：

1. **加载**（`Model::open`）：读 `.hbm`（一个 ELF，里面是描述图、张量、节点、内存空间的
   FlatBuffers 表，以及 BPU 指令、常量和可能有的 SPU 代码），整个文件拷进 BPU 内存一次并做重定位。
   文件需要的 BPU 内存超过 1 GiB 时分两块：常量和其余部分。
2. **建图**（`Graph`）：每个 BPU 节点生成一个 libbpu 任务描述符，与厂商运行时为同一任务生成的
   逐字节相同；每个 CPU 节点配好 bpurt 的核。不认识的东西在这一步之前就被拒绝。
3. **运行**（`run()`，或 `submit()` + `wait()`）：只重复提交已配置的任务；BPU 段之间的 CPU 节点在
   本进程里算。绑定或图像行距变了，只改受影响的描述符里的那几个字段。

bpurt 是共享库，而且必须是：一个进程只能有一份，它持有 BPU 核句柄、所有 BPU 内存的记录和多核图
之间的轮转。进程正常退出时（`std::atexit`）它自己释放全部 libbpu 资源，不留给驱动去收拾。

仓库分层：

```
include/bpurt/  公共头文件：runtime.h · stream.h · status.h · trace.h（bpurt.h 汇总这四个）
                opencv.h（只有头文件）· dnn_compat.h（只有头文件）
src/            hbm_file（.hbm 解析）· descriptor（任务描述符）· bpu（libbpu 调用与资源登记）
                model · graph · image（运行时给的行距）· spu（SPU 调用）
                cpu_kernels · cpu_nn · cpu_nodes · cpu/（CPU 核）· stream · trace · status
python/         nanobind 绑定（_bpurt）+ bpurt 包（numpy 视图、BPU 内存里的数组）
tools/          bpurt-run · bputop
tests/          板上测试：与 libdnn 逐字节比较、流、多核、reset、OpenCV、CPU 核、Python
cmake/          find_package(bpurt) 的配置、pkg-config、version.h 模板
```

## 快速上手

### 1. 安装（一分钟）

预编译的 **linux-aarch64** 包（Python 3.9–3.14）在一个 conda 频道里，板上不用编译：

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge bpurt
python -c "import bpurt; print(bpurt.__version__, bpurt.device())"
# 锁定版本：conda install ... "bpurt=0.3.0"
```

| 包 | 内容 |
|---|---|
| **bpurt** | Python 包 `bpurt`（每个 Python 3.9–3.14 各一份构建），依赖 libbpurt |
| **libbpurt** | C++ 库：`libbpurt.so`、公共头文件、`find_package(bpurt)` 的 CMake 配置和 pkg-config 文件 |

装好后环境里还有命令行工具 `bpurt-run` 和 `bputop`。只用 C++ 的话装库即可：

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge libbpurt
```

> libbpu 不在包里：bpurt 用板子系统镜像自带的那一份（`/usr/hobot/lib`），所以它总与板子的固件和
> BPU 匹配，同一个包在 S100 / S100P / S600 上通用。

### 2. 准备一个模型（一分钟）

板上官方运行时能跑的 `.hbm`，bpurt 都可以试。常见来源：

- 板子系统镜像自带的示例模型；
- D-Robotics **`rdk_model_zoo`** 里预编译好的；
- BCDL 在 Hugging Face 上的 [`ruisv/bcdl-*`](https://huggingface.co/ruisv)，以及 BLLM 的模型包；
- 自己用 OpenExplorer 工具链的 `hb_compile` 转（配方见
  [bcdl-model-zoo](https://github.com/ruisv/bcdl-model-zoo)）。

文件是按 BPU 架构（march）编的：S100 / S100P 用 nash-m、nash-e，S600 用 nash-p。先看看它能不能在
这块板子上跑（不加载进 BPU 内存）：

```bash
bpurt-run info model.hbm
```

### 3. 运行（一分钟）

```bash
bpurt-run perf model.hbm --iters 200   # 随机输入：延迟（min / 中位数）与吞吐
```

在 Python 里就是首屏那段代码；C++ 见下文[用法](#用法)。用 CMake 链接：

```cmake
find_package(bpurt 0.3 CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE bpurt::bpurt)
```

或者用 pkg-config：`pkg-config --cflags --libs bpurt`。

## 用法

完整接口见 [C++ API 参考](docs/CPP_API.zh.md) 和 [Python API 参考](docs/API.zh.md)。

### C++

```cpp
#include <bpurt/bpurt.h>

auto model = bpurt::Model::open("yolo.hbm");
bpurt::Graph g(model, model->graphNames()[0]);

std::memcpy(g.inputData(0), pixels, g.input(0).byte_size);
bpurt::RunOptions o;
o.clean_inputs = true;   // 把 CPU 写的输入刷回内存
g.run(o);                // 输出已经 invalidate，可以直接读
const float* out = static_cast<const float*>(g.outputData(0));
```

一次运行在 BPU 上失败（比如超过 `GraphOptions::timeout_ms` 或 `RunOptions::timeout_ms`）后，图会
标为 `broken()`，拒绝再跑；调用 `g.reset()` 释放被取消的 BPU 任务，之后照常运行，不用重建图。

输入输出放在 `bpurt::Buffer` 里。`Buffer::create()` 通过 libbpu 分配。`Buffer::wrap()` 可以不拷贝地
使用厂商 hb_mem 分配器的内存，比如 UCP、解码器或相机的帧。同一个 Buffer 可以绑到一张图的输出和
另一张图的输入，LLM 的 decode 和 prefill 就是这样交换缓存的。

### Python

```python
import bpurt, numpy as np

m = bpurt.Model.open("yolo.hbm")
g = bpurt.Graph(m)                 # 文件里的第一张图，或 Graph(m, "名字")
outs = g(y, uv)                    # 拷入输入、运行、拷出输出

np.copyto(g.input(0), y)           # 也可以直接写输入视图（零拷贝）
g.run()                            # 默认先 clean 输入，跑完 invalidate 输出
boxes = g.output(0)                # 直接读输出视图
```

- `g.input(i)` / `g.output(i)` 是直接指向 BPU 内存的 numpy 视图，按张量自己的行距排布。
- `bpurt.empty(shape, dtype)` 在 BPU 内存里建 numpy 数组，`bpurt.empty_for(g.inputs[i])` 按某个
  张量的布局（含行填充）建。numpy、OpenCV（`cv2.resize(src, size, dst=a)`）可以原地写它，
  `g.bind_input(i, a)` 不拷贝地交给图；运行时才给行距的图像输入，行距从数组里取。
- `bpurt.Stream`、`bpurt.Event`、`bpurt.bpu_memory()`、`bpurt.trace_start()` 与 C++ 的对应。
- 等待 BPU 的调用会释放 GIL。

从源码构建时，有带 nanobind 的 Python 就会一起编出来：在构建树里用 `PYTHONPATH=build/python`；
装好以后在 `<prefix>/lib/pythonX.Y/site-packages/bpurt`。

### 流和事件

```cpp
bpurt::Stream s;
bpurt::Event done;
bpurt::LaunchArgs a;
a.inputs = {{0, frame}};        // 本次运行用这块输入
a.run.clean_inputs = true;
s.launch(g, a);                 // 在前面排队的工作之后运行
s.host([&] { postprocess(g.outputData(0)); });   // 然后在流的线程里执行这个
s.record(done);
// ... 主线程继续做别的
s.synchronize();                // 等待；有失败就抛出
```

- 同一个流里的工作按顺序执行。不同流之间并发，用事件来排先后和计时。
- 失败会粘住：之后的工作跳过，记录的事件标为失败，`synchronize()` 抛出一次后流恢复可用。
- 共用一个 Scratch 的图（默认同一个模型的图）即使在不同流上也轮流跑；要并发就各给一个 Scratch。
- 完整规则见 `include/bpurt/stream.h` 和 [C++ API 参考](docs/CPP_API.zh.md#流和事件)。

### 与 OpenCV 共用内存

BPU 内存是 CPU 映射着的普通内存，`cv::Mat` 可以直接放在里面：OpenCV 原地写像素，图读同一块内存，
中间没有拷贝（`include/bpurt/opencv.h`，只有头文件，bpurt 本身不链接 OpenCV；OpenCV 4 和 5 都行）。

```cpp
#include <opencv2/imgproc.hpp>
#include <bpurt/opencv.h>

cv::Mat y = bpurt::cv::matFor(g.input(0));    // 按输入张量的布局，含行填充
cv::Mat uv = bpurt::cv::matFor(g.input(1));
i420.rowRange(0, h).copyTo(y);                // OpenCV 直接写 BPU 内存
cv::merge(std::vector<cv::Mat>{u, v}, uv);
bpurt::cv::bindInput(g, 0, y);                // 图读这些字节；行距运行时给的输入，从 Mat 的 step 取
bpurt::cv::bindInput(g, 1, uv);
g.run(o);                                     // o.clean_inputs = true：先把 CPU 缓存写回
```

- `bpurt::cv::allocator()` 是一个 `cv::MatAllocator`，用它创建的 Mat 都在 BPU 内存里；
  `cv::Mat::setDefaultAllocator(bpurt::cv::allocator())` 后，OpenCV 新建的 Mat（比如 `cv::resize`
  的输出）也都在。
- `bpurt::cv::bufferOf(m)` 找到 Mat（包括 ROI）所在的 Buffer 和偏移；底下是 `Buffer::containing(p)`，
  任何指向 bpurt 缓冲的 CPU 地址都能找回它的 Buffer。
- 唯一要管的是 CPU 缓存：CPU 写完、BPU 读之前 `clean`，BPU 写完、CPU 读之前 `invalidate`
  （`run()` 按 `RunOptions` 替绑在图上的张量做这两件事）。

### 矩阵乘：bpurt::ops

```cpp
#include <bpurt/ops.h>
bpurt::ops::gemmS8S32(M, N, K, A, lda, B, ldb, C, ldc);   // int8 × int8 → 精确的 int32
```

```python
c = bpurt.ops.gemm_s8(a, b)          # numpy int8 → int32；bpurt.ops.last() 说明在哪里跑、花了多久
```

板上没有编译器，所以 BPU 这一半是离线编好的 32 个 tile 图（`ops/gemm_nashm.hbm`，1 MB，装在
`<prefix>/share/bpurt/ops`）。任意 M × K × N 都靠切块完成：A、B 按块拷进 BPU 内存（补零），各个 tile
接连在 BPU 上跑，CPU 同时把算完的 tile 拷进 C，K 超过最大 tile 的部分在 CPU 上相加。BPU 赢不了的
尺寸在 CPU 上算（int8 点积核，用满所有核）；`Auto` 按各 tile 实测的耗时估计，选更快的那个。每个元素都
是精确的和，两种设备都一样。只用于 S100 / S100P：S600 的张量引擎在和超过 2^16 后只保留约 16 位有效
数字，给不出精确结果，那里一律在 CPU 上算。实测数字见[性能基准](#性能基准)。

### 多核（S600）

编给多个核的图自动占用 0..n-1 号核。编给单核的图，用 `GraphOptions::core` 指定在哪个核上跑
（Python 里是 `Graph(m, core=2)`）。要用满 4 个核，就每个核建一个 Graph，各配一个 Scratch 和一个
流，和 CUDA 多卡的用法一样。放到 1–3 号核时，任务描述符与厂商运行时为同一个核生成的逐字节相同。

也可以不指定核：`GraphOptions::core = bpurt::kAnyCore`（Python 里 `core=bpurt.ANY_CORE`）时，图为
每个核各备一套任务，每次运行去本进程在途工作最少的那个核，`lastRun().core` 记下去了哪个。几个这样
的图各配一个 Scratch，从多个线程或流里一起跑，就会自己分摊到各核上。`bpurt-run perf --cores 4 --any`
可以测。实测数字见[性能基准](#性能基准)。

### 时间线（profiler）

```bash
BPURT_TRACE=trace.json ./my_app     # 进程退出时写出
```

用 Perfetto（ui.perfetto.dev）或 chrome://tracing 打开，能看到：

- 每次图运行；
- 每个 BPU 节点，按核分轨；
- 每段 CPU 节点，按算子名标注；
- 流的 host 函数和等待。

代码里也可以用 `bpurt::traceStart(path)` / `traceStop()` 只录一段。BPU 的时间是主机看到的时间，
包括在核上排在别的工作后面的那段。关掉时每一步只多一次 relaxed 原子读。

### 命令行：bpurt-run

```bash
bpurt-run info model.hbm               # 每张图的输入输出、CPU 算子、能否在本板运行（不加载）
bpurt-run perf model.hbm --iters 200   # 随机输入：延迟（min/中位数）与吞吐
bpurt-run perf model.hbm --cores 4     # S600：每核一份图、一个流
bpurt-run perf model.hbm --cores 4 --any   # 不分核，每次运行去最闲的核
```

`perf` 还有 `--graph NAME`、`--warmup N`、`--threads N`（CPU 节点的线程数）和 `--trace FILE`。

### 内存与负载：bputop

`bpurt::bpuMemory()` 和 `bpurt::bpuStatus()` 只读 /proc 和 sysfs，不分配内存。`bputop` 用的就是
它们，类似 nvtop：

```bash
bputop            # 交互界面：q 退出，s 切换排序，+/- 调刷新间隔，h 帮助
bputop --once     # 打印一次
bputop --json     # 机器可读
sudo bputop       # 看得到所有进程的 BPU 内存（普通用户只看得到自己的进程）
```

不要用"一直分配到失败"的办法探测剩余 BPU 内存：那会让别的进程同时分配失败，而 ION 在跨区分配
失败时的出错路径可能让内核崩溃。

### 环境变量

| 变量 | 作用 |
|---|---|
| `BPURT_TRACE=file.json` | 记录整个进程的时间线，退出时写出 |
| `BPURT_TRACE_MAX=n` | 时间线最多记多少个事件（默认 2,000,000，超出时在文件里注明） |
| `BPURT_CPU_THREADS=n` | CPU 节点的线程数（含调用线程，最多 16）；`GraphOptions::cpu_threads` 优先 |
| `BPURT_REFUSE=a.hbm:b.hbm` | 把列出的文件当作不能运行（按真实路径比较），用来测试上层程序的回退路径 |
| `BPURT_TASK_RING=1` | 每张图只占每个核一个 BPU 任务，提交每个节点时再指向它的描述符；占的任务 ID 少（全板 1022 个，所有进程共用），每个节点每个核多约 9 µs。不设时每个节点常驻一个任务，任务 ID 不够时自动改用这种方式 |
| `BPURT_OPS_DIR=dir` | `bpurt::ops` 先在这里找核包（`gemm_<march>.hbm`），再找 `<libdir>/../share/bpurt/ops` |

## 支持范围

| 板子 | 文件 | 说明 |
|---|---|---|
| S100P、S100（1 个 BPU 核） | nash-m、nash-e | |
| S600（4 个 BPU 核） | nash-p | 包括多核编译的图，以及用 L2M（`max_l2m_size`）编译的图 |

- **CPU 算子**：
  - MatMul（f32；二维、多维时前导维折成一个 batch，可以 batch 广播）、Linear（f32、f16）、
    LayerNorm 和 LayerNormNoAffine（f32、f16，任意归约轴）；
  - quantize / dequantize、按行动态量化的 BlockQuantize 和 int8 的 BlockQuantizedTransRhsMatmul；
  - Sort（f32、f16、s8、s16、s32、s64，任意轴；相等的值、±0 和 NaN 排到哪里都与厂商的核相同）；
  - Cast、ReduceSum、Softmax、Resize2dBilinearNHWC、Greater、ScatterND、GatherND，以及只改视图的节点。

  每个核的结果都与厂商自己的核逐位相同；厂商的核会越界读写的地方（索引越界），bpurt 抛出
  `bpurt::Error`。f32 MatMul 有两种算法，用 `GraphOptions::matmul` 选：`Stock`（默认）与厂商的核
  逐位相同；`Fused` 用乘加融合，更快，与 BLLM 给厂商运行时的 CPU 插件相同。
- **图像输入**：NV12 的亮度、色度两个平面，行距在运行时给，可以直接用解码器或相机放帧的地方。
  S100 / S100P 的文件要求 32 字节对齐，S600 的要求 64 字节。
- **量化张量**：厂商 LLM 工具链产出的 s16 输入、缓存和 logits，scale 与 libdnn 给出的一致。
- **SPU 调用**：BPU 节点调用 SPU（BPU 里的 RISC-V 核，编译器把 TopK 放在那里；工具链 4.4.8 也把 Sort
  放在那里，4.7.5 起 Sort 在 CPU 上）上的代码。代码由 BPU 固件装载和链接，bpurt 给它备好代码的拷贝和
  两张表，与厂商运行时生成的逐字节相同。支持 nash-m 和 nash-p 的文件，单核编译和多核编译的节点都支持。
  S600 上每个核各有一份拷贝，与厂商运行时一样：每个核的固件按这个核看到的地址链接它要运行的那一份。
- **L2M**：S600 的 BPU 有 24 MiB 片上 L2 内存，用 `max_l2m_size` 编译的图把一部分临时数据放在那里（四核的图
  每个核一块，每个核的任务都要访问全部四块）。bpurt 像厂商运行时一样，从 hb_mem 的 SRAM 堆按核各取一块
  6 MiB 的分区、给每个核都映射上，按厂商的规则排布（按节点列出的顺序，放进第一个放得下的分区，按文件要求
  对齐），任务描述符与厂商运行时生成的逐字节相同。一个进程只有一份 L2M：用到它的图轮流跑，即使各用各的
  Scratch。L2M 属于整块板，一个进程占着的部分别的进程拿不到；拿不到时建图抛出 `bpurt::Error`。
- **文件描述**：厂商 LLM 工具链嵌在语言模型里的配置（JSON，可达数 MB），即 `hbDNNGetHBMDesc` 返回
  的内容，`Model::fileDescription()` 不加载文件就能读出。

遇到不认识的东西就在加载时拒绝，并说明原因，不会猜着运行。`bpurt::Model::describe()`（Python 里
`bpurt.Model.describe()`，命令行 `bpurt-run info`）可以在不加载的情况下列出每张图能不能跑。

## 性能基准

除非另外注明，都在 **RDK S100P** 上测得；表中是 libdnn → bpurt。前三组（CPU 节点多的模型、CPU 核、经
BCDL 的模型）的输出都与 libdnn 逐位相同。

**CPU 节点多的模型**，整模型端到端：

| 模型 | libdnn | bpurt |
|---|---|---|
| OSNet（带 InstanceNorm） | 80.9 ms | **8.4 ms** |
| ResNet-18 分类 | 0.93 ms | **0.85 ms** |
| 分块量化 Linear 基准 | 13.1 s | **0.92 s** |
| SigLIP 变体（SPU 上的 Sort，CPU 上的 LayerNorm / Linear / Cast） | 29.6 ms · 70.9 ms | **12.3 ms · 31.1 ms** |
| SigLIP 变体，f16 Linear 在 CPU 上 | 52.6 s | **3.5 s** |
| 4 个带 SPU TopK 的检测模型 | 27.2 · 47.1 · 26.3 · 63.5 ms | 27.2 · 47.0 · 26.2 · **51.0 ms** |

**CPU 核单独对比**（`bpurt_kernels_vs_stock --time`：同样的张量直接调两边的核，3 次取最小；
不在计时锁下，仅供参考）：

| 核 | 厂商 | bpurt |
|---|---|---|
| LayerNorm（OSNet） | 20.9 ms | **1.55 ms** |
| f16 Linear 1152×1152（SigLIP） | 1525 ms | **108 ms** |
| f16 Linear 4304×1152（SigLIP） | 5697 ms | **387 ms** |
| BlockQuantize | 9.0 ms | **0.56 ms** |
| 分块量化 MatMul | 14.0 ms | **0.86 ms** |
| Sort，一行 5000 个 f32（工具链 4.7.5） | 0.55 ms | **0.06 ms** |

**经 BCDL**（推理耗时，中位数，三种运行时交替背靠背；“libdnn”是厂商原样，BCDL 默认给它加自己的 CPU 核）：

| 模型 | libdnn | libdnn + BCDL 的 CPU 核 | bpurt |
|---|---|---|---|
| YOLO26n 检测 | 1.14 ms | 1.14 ms | **0.98 ms** |
| LingBot 深度补全（int16） | 1439.6 ms | 894.4 ms | 894.4 ms |
| PointPillars 体素编码器 | 285.7 ms | 21.1 ms | **14.2 ms** |
| PointPillars 骨干 | 105.6 ms | 14.5 ms | **13.9 ms** |
| PP-OCR 识别 | 4.78 ms | 4.78 ms | **2.83 ms** |
| Silero VAD | 0.34 ms | 0.33 ms | **0.22 ms** |

**LLM（经 BLLM，S100P）**：每格依次是厂商原样的 libdnn / 加 BLLM CPU 插件的 libdnn / bpurt（中位数，每次运行一个进程、三种交替）：

| 模型 | 每块 prefill | 首字延迟（300 token） | BPU 内存 |
|---|---|---|---|
| Qwen3.5-0.8B | 282 / 172 / **155** ms | 2.83 / 1.72 / **1.55** s | 1370 / 1370 / **1256** MiB |
| Qwen3.5-2B | 306 / 195 / **179** ms | 3.05 / 1.95 / **1.79** s | 2478 / 2478 / **2362** MiB |
| Qwen3.5-4B | 698 / 403 / **375** ms | 6.98 / 4.03 / **3.75** s | 5637 / 5637 / **5325** MiB |

**S600 多核**：每核一张图、一个 Scratch、一个流，32 帧：

| 模型 | 1 核 | 2 核 | 4 核 |
|---|---|---|---|
| yolov5x 672 | 263.8 ms | 133.1 ms | 68.8 ms |
| yolo11n 640 | 25.5 ms | 13.6 ms | 8.1 ms |

`kAnyCore`：S600 上 8 张图、8 个线程（yolo11n、yolov5x，每张图 40 次），每个核正好分到四分之一的
运行，输出逐位相同；吞吐与手工分核相同（yolov5x 4 核 473 vs 474 次/秒）。

**LLM（经 BLLM，S600，Qwen3.5-4B；libdnn 一侧带 BLLM 的 CPU 插件）**：

| | libdnn | bpurt |
|---|---|---|
| 一个 prefill 块 | 415.2 ms | **185.6 ms**（2.24×） |
| 300 token 提示的首字 | 4136 ms | **1856 ms** |
| decode | 14.31 tok/s | **14.84 tok/s** |
| BPU 内存 | 17711 MiB | **13476 MiB**（−24%） |
| 970 token 提示的一轮对话 | 20.2 s | **12.7 s** |

**用 L2M 的图（经 BLLM，S600，PaddleOCR-VL-1.8 的四核版，视觉塔和解码器都用 L2M）**：四张版面元素各跑
3 轮取最好，两种运行时交替跑。libdnn 是原样的（关掉 BLLM 的 CPU 插件；这两个文件没有 CPU 节点，开不开
插件一样），L2M 切分按 BLLM 给的 `6:6:6:6`。145 个版面元素的回复与 libdnn 逐字相同。

| | libdnn | bpurt |
|---|---|---|
| 视觉塔（一张图） | 98–114 ms | **94–110 ms** |
| 首字 | 172–253 ms | **167–247 ms** |
| decode | 162–170 tok/s | **189–199 tok/s**（+17%） |

**int8 矩阵乘**（`bpurt::ops`，每个元素都是精确的 int32 和），整个调用——包括拷进拷出 BPU 内存——的中位数，
对比 `bpurt::ops` 自己用满 6 个核的 CPU 核；每一行 `Device::Auto` 都选中了更快的那个：

| M × K × N | CPU，6 线程 | BPU | |
|---|---|---|---|
| 384 × 384 × 384 | 0.20 ms | 0.26 ms | 用 CPU |
| 512 × 512 × 512 | 0.47 ms | **0.29 ms** | 1.6× |
| 1024 × 1024 × 1024 | 3.30 ms | **0.68 ms** | 4.8× |
| 2048 × 2048 × 2048 | 24.9 ms | **2.33 ms** | 10.7× |
| 4096 × 4096 × 4096 | 196 ms | **13.7 ms** | 14.3× |
| 32 × 4096 × 4096 | 7.07 ms | **1.65 ms** | 4.3× |
| 128 × 4096 × 4096 | 11.6 ms | **1.71 ms** | 6.8× |
| 512 × 4096 × 4096 | 29.5 ms | **2.82 ms** | 10.4× |
| 4096 × 4096 × 128 | 7.38 ms | **1.45 ms** | 5.1× |
| 4096 × 256 × 4096 | 23.1 ms | **4.90 ms** | 4.7× |

单个 tile 最高 16 TOPS（2048 × 1536 × 2048 用 0.81 ms）；整个 4096³ 调用连拷贝在内 10 TOPS。进程里第一次用到 BPU
的调用还要打开驱动，约 0.7 s，与加载任何模型一样。

与同一块板上的 numpy 对比（Python，中位数；numpy 的 float32 矩阵乘走它的 BLAS，只有每个和都小于 2^24
时才精确；int32 矩阵乘没有 BLAS）：

| M × K × N | numpy int32 `@` | numpy float32 `@` | `bpurt.ops`，CPU | `bpurt.ops`，BPU |
|---|---|---|---|---|
| 512³ | 331 ms | 1.74 ms | 0.49 ms | **0.36 ms** |
| 1024³ | 4956 ms | 12.6 ms | 3.35 ms | **0.76 ms** |
| 2048³ | — | 96.6 ms | 25.0 ms | **2.34 ms** |
| 4096³ | — | 765 ms | 201 ms | **17.1 ms** |
更多模型（官方 LLM 2.0 包等）的数字见 [BLLM](https://github.com/ruisv/bllm) 的更新日志。

在板上复现：`bpurt-run perf` 测单个模型；`tests/board_test.sh` 在比较之后给两种运行时计时，每种
在自己的进程里跑、交替进行（libdnn、bpurt、bpurt、libdnn），并持有一个锁文件，用同一个锁的其他
程序这时不会占用 BPU。

## 文档

| 文档 | 涵盖内容 |
|---|---|
| [`docs/API.zh.md`](docs/API.zh.md) | **Python API 参考** —— `import bpurt` 的每个类、函数、属性和常量，附用法。（[English](docs/API.md)） |
| [`docs/CPP_API.zh.md`](docs/CPP_API.zh.md) | **C++ API 参考** —— `include/bpurt/` 下的每个头文件：运行时、流、状态、时间线、OpenCV、hbDNN 兼容。（[English](docs/CPP_API.md)） |
| [`CONTRIBUTING.zh.md`](CONTRIBUTING.zh.md) | 如何在板上构建、测试并提交改动；验收线与编码约定。（[English](CONTRIBUTING.md)） |
| [`CHANGELOG.zh.md`](CHANGELOG.zh.md) | 更新日志（Keep a Changelog / SemVer）。（[English](CHANGELOG.md)） |

公共头文件在 [`include/bpurt/`](include/bpurt/)，每个头文件开头的注释写明了规则；命令行工具的源码在
[`tools/`](tools/)。

## 运行环境要求

- 一块 **RDK S100 / S100P / S600** 开发板（RDK OS，aarch64），系统镜像自带 libbpu：头文件
  `hb_bpu.h` 和 `libbpu.so`，默认在 `/usr/hobot`。
- 编译好的 `.hbm` 与 BPU 架构相关：S100 / S100P 跑 nash-m、nash-e，S600 跑 nash-p。
- 从源码构建：CMake ≥ 3.22、C++17 编译器（板上是 GCC 11）、Ninja（可选）。
- Python 包：Python 3.9–3.14 和 numpy；从源码构建还要 nanobind。
- 可选：OpenCV 4 或 5（`bpurt/opencv.h`）。
- `bputop` 只依赖 C++ 标准库，不需要 hobot 的任何库。

## 从源码构建

在板上构建：

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
cmake --install build --prefix "$CONDA_PREFIX"   # 或任何前缀
```

这会构建 `libbpurt.so`、`bpurt-run`、`bputop`、板上测试程序，以及（有带 nanobind 的 Python 时）
Python 包。CMake 选项：

| 选项 | 默认 | 作用 |
|---|---|---|
| `BPURT_BPU_ROOT` | `/usr/hobot` | 找 `include/hb_bpu.h` 和 `lib/libbpu.so` 的目录 |
| `BPURT_BUILD_PYTHON` | `ON` | 构建 Python 包（需要 nanobind） |
| `BPURT_BUILD_TESTS` | `ON` | 构建板上测试程序 |
| `BPURT_BUILD_BPUTOP` | `ON` | 构建 `bputop` |
| `BPURT_HBTL_INCLUDE_DIR` | 空 | 厂商 CPU 核的头文件（`ude/`、`hbtl/`），只有 `bpurt_kernels_vs_stock` 需要 |

找不到 libbpu 时（比如不在板上）只构建 `bputop`，并给出一条警告。

`bpurt::ops` 的核包（`ops/gemm_nashm.hbm` 和它的清单 `.json`）随安装放进 `<prefix>/share/bpurt/ops`；
在构建目录里直接跑时设 `BPURT_OPS_DIR=ops`。核包在转换机上用 `tools/ops/gen_gemm.py` 生成（同样的工具链
生成的文件逐字节相同），再在板上用 `tools/ops/time_pack.py` 把每个 tile 的实测耗时写进清单，见
[`CONTRIBUTING.zh.md`](CONTRIBUTING.zh.md)。

其他工程用 `find_package(bpurt)` 后链接 `bpurt::bpurt`，或者用 pkg-config `bpurt`。CMake 包按次版本
兼容：0.3 的程序要 0.3.x 的库。

## 测试

都在板上跑。验收线：与厂商运行时 libdnn 逐字节相同。

| 程序 | 内容 |
|---|---|
| `bpurt_compare` | 与 libdnn 逐字节比较每个输出，另测计时、长时间运行、失败路径（`tests/compare.cc`） |
| `tests/board_test.sh` | 对一批模型跑上面这些 |
| `bpurt_stream_test` | 流和事件的结果与同步运行一致；顺序、跨流等待、失败传递 |
| `bpurt_anycore_test` | `kAnyCore` 的图从多个线程一起跑，每次的输出都与 0 号核上的参照逐位相同；多核板上每个核都用到 |
| `bpurt_turn_test` | 两张多核编译的图从两个线程一起跑，优先级相同和不同各几轮，每次的输出都与参照逐位相同，没有超时 |
| `bpurt_reset_test` | 故意超时让一次运行失败，`reset()` 后输出与之前逐位相同，内存不变 |
| `bpurt_opencv_test` | BPU 内存里的 `cv::Mat`：分配、ROI、OpenCV 原地写入后绑给图，与拷贝像素的结果逐位相同 |
| `bpurt_kernels_vs_stock` | CPU 核与厂商的核直接对比（需要厂商的 CPU 核头文件） |
| `bpurt_ops_test` | `bpurt::ops` 的 int8 矩阵乘：两种设备的结果与 int64 参照逐元素相同（随机、±128 极值、不在 tile 网格上的尺寸、未对齐的行、K 切成多段、int32 回绕），另有计时和 CPU / BPU 分界扫描 |
| `bpurt_desc_dump` | 不运行，只输出生成的任务描述符，或与另一个运行时抓到的描述符逐字节比较 |
| `tests/test_python.py` | Python 包。设了 `BPURT_REF_PYTHON`（带厂商 `hbm_runtime` 的 Python）时，逐元素与 libdnn 对比 |

```bash
tests/board_test.sh "model.hbm:graph" "llm.hbm:prefill,decode"
./build/bpurt_stream_test model.hbm
BPURT_TEST_MODELS="a.hbm b.hbm" PYTHONPATH=build/python pytest -q tests/test_python.py
```

每个程序的用法和环境变量见 [`CONTRIBUTING.zh.md`](CONTRIBUTING.zh.md#测试)。

## 参与贡献

欢迎 issue 和 pull request。完整指南见 [`CONTRIBUTING.zh.md`](CONTRIBUTING.zh.md)，要点：

- **在哪儿编辑都行，在板上构建和测试。** libbpu 只在 RDK 板子上。
- **逐位一致是验收线。** 改动运行时或 CPU 核后，`bpurt_compare` / `tests/board_test.sh` 对 libdnn
  必须仍然逐字节相同；CPU 核还要过 `bpurt_kernels_vs_stock`。
- **不认识的就拒绝。** 只接受在厂商运行时上对照过的东西，其余在加载时拒绝并说明原因。
- **提交信息** 写清改了什么、为什么、在哪块板上怎么验证的；对用户可见的变更同时记进
  [`CHANGELOG.md`](CHANGELOG.md) 和 [`CHANGELOG.zh.md`](CHANGELOG.zh.md)。

## 相关项目

- [**BCDL**](https://github.com/ruisv/bcdl) —— RDK BPU 上的视觉 + 语音框架，默认用 bpurt 跑模型。
- [**BLLM**](https://github.com/ruisv/bllm) —— RDK BPU 上的 LLM / VLM 运行时，默认用 bpurt 跑模型。

## 致谢

- **D-Robotics** —— RDK S100 / S100P / S600 平台、驱动库 libbpu、OpenExplorer 工具链，以及作为
  参照的官方运行时。
- **[nanobind](https://github.com/wjakob/nanobind)** —— Python 绑定层。
- **[OpenCV](https://opencv.org/)** —— `bpurt/opencv.h` 所对接的图像库。
- **[Perfetto](https://perfetto.dev/)** —— 查看时间线。

## 许可证

bpurt 以 **Apache License 2.0** 授权 —— 见 [`LICENSE`](LICENSE)。
