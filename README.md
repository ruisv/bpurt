# bpurt

[English](README.en.md)

bpurt 在 D-Robotics RDK S100 / S100P / S600 上运行编译好的 BPU 模型（`.hbm`）。它只经过板子自带的用户态驱动库 libbpu 的公开头文件，不使用 libdnn、libhbrt4、libhbtl。

- **模型文件自己解析**：图、张量、节点、内存空间、重定位都由 bpurt 读出。整个文件只拷进 BPU 内存一次，同一文件里的各张图共用权重。
- **任务描述符自己生成**：每个 BPU 节点对应一个 libbpu 任务，描述符在加载时建好，之后只重复提交。
- **CPU 节点自己算**：BPU 段之间的 CPU 节点用 bpurt 自己的 NEON 核，结果与厂商的核逐位相同。
- **与 libdnn 共存**：同一进程里两者都能正常工作。
- **流和事件**：类似 CUDA stream，可以把 BPU 和 CPU 的工作异步排队。
- **bputop**：BPU 监视器，类似 nvtop，只读 /proc 和 sysfs。
- **bpurt-run**：查看模型、测延迟和吞吐，类似厂商的 hrt_model_exec。
- **时间线**：`BPURT_TRACE=file.json` 记录图运行、BPU 节点和 CPU 节点，可在 Perfetto 里查看。

## 支持范围

| 板子 | 文件 | 说明 |
|---|---|---|
| S100P、S100（1 个 BPU 核） | nash-m、nash-e | |
| S600（4 个 BPU 核） | nash-p | 包括多核编译的图 |

- **CPU 算子**：
  - MatMul（f32）、Linear（f32、f16）、LayerNorm 和 LayerNormNoAffine（f32、f16，任意归约轴）；
  - quantize / dequantize、按行动态量化的 BlockQuantize 和 int8 的 BlockQuantizedTransRhsMatmul；
  - Cast、ReduceSum、Softmax、Resize2dBilinearNHWC、Greater、ScatterND、GatherND，以及只改视图的节点。

  每个核的结果都与厂商自己的核逐位相同。厂商的 LayerNorm、Linear、分块量化 MatMul 是标量参考实现，bpurt 的向量化版本在 S100P 上快 6–16 倍（整模型例子：一个用 InstanceNorm 的 OSNet 81 → 8.4 ms）。
  - f32 MatMul 有两种算法，用 `GraphOptions::matmul` 选：`Stock`（默认）与厂商的核逐位相同；`Fused` 用乘加融合，更快，与 BLLM 给厂商运行时的 CPU 插件相同。
- **图像输入**：NV12 的亮度、色度两个平面，行距在运行时给。S100 / S100P 的文件要求 32 字节对齐，S600 的要求 64 字节。
- **量化张量**：厂商 LLM 工具链产出的 s16 输入、缓存和 logits，scale 与 libdnn 给出的一致。
- **SPU 调用**：BPU 节点调用 SPU（BPU 里的 RISC-V 核，编译器把 TopK、Sort 放在那里）上的代码。代码由 BPU 固件装载和链接，bpurt 给它备好代码的拷贝和两张表，与厂商运行时生成的逐字节相同。目前只有 nash-m 的文件。

遇到不认识的东西就在加载时拒绝，并说明原因，不会猜着运行。`bpurt::Model::describe()` 可以在不加载的情况下列出每张图能不能跑。测试上层程序的回退路径（比如退回厂商运行时）时，可以设 `BPURT_REFUSE=a.hbm:b.hbm`，把列出的文件当作不能运行。

## 构建（在板子上）

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
cmake --install build --prefix "$CONDA_PREFIX"   # 或任何前缀
```

其他工程用 `find_package(bpurt)` 后链接 `bpurt::bpurt`，或者用 pkg-config `bpurt`。libbpu 默认在 `/usr/hobot`，可用 `-DBPURT_BPU_ROOT` 改。

bpurt 是共享库，而且必须是：一个进程只能有一份，它持有 BPU 核句柄、所有 BPU 内存的记录和多核图之间的轮转。

## 用法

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

一次运行在 BPU 上失败（比如超过 `GraphOptions::timeout_ms` 或 `RunOptions::timeout_ms`）后，图会标为 `broken()`，拒绝再跑；调用 `g.reset()` 释放被取消的 BPU 任务，之后照常运行，不用重建图。

输入输出放在 `bpurt::Buffer` 里。`Buffer::create()` 通过 libbpu 分配。`Buffer::wrap()` 可以不拷贝地使用厂商 hb_mem 分配器的内存，比如 UCP、解码器或相机的帧。同一个 Buffer 可以绑到一张图的输出和另一张图的输入，LLM 的 decode 和 prefill 就是这样交换缓存的。

### Python

```python
import bpurt, numpy as np

m = bpurt.Model.open("yolo.hbm")
g = bpurt.Graph(m)                 # 文件里的第一张图，或 Graph(m, "名字")
outs = g(image)                    # 拷入输入、运行、拷出输出

np.copyto(g.input(0), image)       # 也可以直接写输入视图（零拷贝）
g.run()                            # 默认先 clean 输入，跑完 invalidate 输出
boxes = g.output(0)                # 直接读输出视图
```

- `g.input(i)` / `g.output(i)` 是直接指向 BPU 内存的 numpy 视图，按张量自己的行距排布。
- `bpurt.empty(shape, dtype)` 在 BPU 内存里建 numpy 数组，`bpurt.empty_for(g.inputs[i])` 按某个张量的布局（含行填充）建。numpy、OpenCV（`cv2.resize(src, size, dst=a)`）可以原地写它，`g.bind_input(i, a)` 不拷贝地交给图；运行时才给行距的图像输入，行距从数组里取。
- `bpurt.Stream`、`bpurt.Event`、`bpurt.bpu_memory()`、`bpurt.trace_start()` 与 C++ 的对应。
- 等待 BPU 的调用会释放 GIL。

构建时有带 nanobind 的 Python 就会一起编出来：
- 在构建树里用 `PYTHONPATH=build/python`；
- 装好以后在 `<prefix>/lib/pythonX.Y/site-packages/bpurt`。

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
- 规则见 `include/bpurt/stream.h`。

### 与 OpenCV 共用内存

BPU 内存是 CPU 映射着的普通内存，`cv::Mat` 可以直接放在里面：OpenCV 原地写像素，图读同一块内存，中间没有拷贝（`include/bpurt/opencv.h`，只有头文件，bpurt 本身不链接 OpenCV）。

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

- `bpurt::cv::allocator()` 是一个 `cv::MatAllocator`，用它创建的 Mat 都在 BPU 内存里；`cv::Mat::setDefaultAllocator(bpurt::cv::allocator())` 后，OpenCV 新建的 Mat（比如 `cv::resize` 的输出）也都在。
- `bpurt::cv::bufferOf(m)` 找到 Mat（包括 ROI）所在的 Buffer 和偏移；底下是 `Buffer::containing(p)`，任何指向 bpurt 缓冲的 CPU 地址都能找回它的 Buffer。
- 唯一要管的是 CPU 缓存：CPU 写完、BPU 读之前 `clean`，BPU 写完、CPU 读之前 `invalidate`（`run()` 按 `RunOptions` 替绑在图上的张量做这两件事）。

### 多核（S600）

编给多个核的图自动占用 0..n-1 号核。编给单核的图，用 `GraphOptions::core` 指定在哪个核上跑（Python 里是 `Graph(m, core=2)`）。

要用满 4 个核，就每个核建一个 Graph，各配一个 Scratch 和一个流，和 CUDA 多卡的用法一样。S600 上 32 帧的实测：

| 模型 | 1 核 | 2 核 | 4 核 |
|---|---|---|---|
| yolov5x 672 | 263.8 ms | 133.1 ms | 68.8 ms |
| yolo11n 640 | 25.5 ms | 13.6 ms | 8.1 ms |

放到 1–3 号核时，任务描述符与厂商运行时为同一个核生成的逐字节相同。

也可以不指定核：`GraphOptions::core = bpurt::kAnyCore`（Python 里 `core=bpurt.ANY_CORE`）时，图为每个核各备一套任务，每次运行去本进程在途工作最少的那个核，`lastRun().core` 记下去了哪个。几个这样的图各配一个 Scratch，从多个线程或流里一起跑，就会自己分摊到各核上。S600 上 8 个图、8 个线程，每个核正好分到四分之一的运行，输出逐位相同；吞吐与手工分核相同（yolov5x 4 核 473 vs 474 次/秒）。`bpurt-run perf --cores 4 --any` 可以测。

### 时间线（profiler）

```bash
BPURT_TRACE=trace.json ./my_app     # 进程退出时写出
```

用 Perfetto（ui.perfetto.dev）或 chrome://tracing 打开，能看到：
- 每次图运行；
- 每个 BPU 节点，按核分轨；
- 每段 CPU 节点，按算子名标注；
- 流的 host 函数和等待。

代码里也可以用 `bpurt::traceStart(path)` / `traceStop()` 只录一段。

### 命令行：bpurt-run

```bash
bpurt-run info model.hbm               # 每张图的输入输出、CPU 算子、能否在本板运行（不加载）
bpurt-run perf model.hbm --iters 200   # 随机输入：延迟（min/中位数）与吞吐
bpurt-run perf model.hbm --cores 4     # S600：每核一份图、一个流
```

### 内存与负载

`bpurt::bpuMemory()` 和 `bpurt::bpuStatus()` 只读 /proc 和 sysfs，不分配内存。`bputop` 用的就是它们：

```bash
bputop            # 交互界面：q 退出，s 切换排序，+/- 调刷新间隔
bputop --once     # 打印一次
bputop --json     # 机器可读
```

## 测试（在板子上）

| 程序 | 内容 |
|---|---|
| `bpurt_compare` | 与 libdnn 逐字节比较每个输出，另测计时、长时间运行、失败路径（`tests/compare.cc`） |
| `tests/board_test.sh` | 对一批模型跑上面这些 |
| `bpurt_stream_test` | 流和事件的结果与同步运行一致；顺序、跨流等待、失败传递 |
| `bpurt_kernels_vs_stock` | CPU 核与厂商的核直接对比（需要厂商 kernel 头文件） |
| `bpurt_desc_dump` | 不运行，只输出生成的任务描述符 |
| `bpurt_reset_test` | 故意超时让一次运行失败，`reset()` 后输出与之前逐位相同，内存不变 |
| `bpurt_opencv_test` | BPU 内存里的 `cv::Mat`：分配、ROI、OpenCV 原地写入后绑给图，与拷贝像素的结果逐位相同 |
| `tests/test_python.py` | Python 包。设了 `BPURT_REF_PYTHON`（带厂商 `hbm_runtime` 的 Python）时，逐元素与 libdnn 对比 |

## 许可

Apache-2.0
