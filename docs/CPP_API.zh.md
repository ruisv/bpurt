# bpurt C++ API 参考

[English](CPP_API.md) | **简体中文**

C++ 库（命名空间 `bpurt`）的完整参考。[`include/bpurt/`](../include/bpurt/) 下的公共头文件才是唯一
权威 —— 每个头文件开头的注释写明了它的规则；本文档对它们做汇总并附用法。Python 包见
[`API.zh.md`](API.zh.md)；两边的名字一一对应（C++ camelCase ⇄ Python snake_case）。

- [链接](#链接) · [约定](#约定) · [完整示例](#完整示例)
- `runtime.h`：[版本](#版本) · [错误与元素类型](#错误与元素类型) · [TensorInfo](#tensorinfo) ·
  [GraphInfo](#graphinfo) · [Buffer](#buffer) · [Scratch](#scratch) · [Model](#model) ·
  [图的选项](#图的选项) · [Graph](#graph) · [图像输入](#图像输入) · [进程级函数](#进程级函数)
- `stream.h`：[流和事件](#流和事件) · [设备](#设备)
- `status.h`：[BPU 内存与负载](#bpu-内存与负载)
- `trace.h`：[时间线](#时间线)
- `opencv.h`：[OpenCV](#opencv)
- `ops.h`：[BPU 上的矩阵乘](#bpu-上的矩阵乘opsh)
- `dnn_compat.h`：[hbDNN 张量属性](#hbdnn-张量属性)
- [环境变量](#环境变量) · [命令行工具](#命令行工具)

## 链接

总头文件带入 `runtime.h`、`stream.h`、`status.h` 和 `trace.h`：

```cpp
#include <bpurt/bpurt.h>
```

`opencv.h` 和 `dnn_compat.h` 是只有头文件的附加部分，需要时自己包含。用 CMake 时，
`find_package(bpurt)` 提供 `bpurt::bpurt` 目标（头文件、库及其线程依赖）：

```cmake
find_package(bpurt 0.3 CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE bpurt::bpurt)
```

或者用 pkg-config：`pkg-config --cflags --libs bpurt`。CMake 包按次版本兼容（0.3 接受 0.3.x），库的
soname 带主、次版本号（`libbpurt.so.0.3`）：对着 0.2 编译的程序要为 0.3 重新编译。

libbpurt 私有地链接 libbpu；`runtime.h`、`stream.h`、`status.h`、`trace.h` 都不包含厂商头文件，所以
对着 bpurt 编译的程序不需要 hobot 的头文件。bpurt 有意做成共享库：一个进程只能有**一份**，它持有 BPU
核句柄、每块 BPU 内存的记录（退出时释放）和多核图之间的轮转。不要把它静态链接进同一进程的两个库。

凡是碰到 BPU 的都只能在 RDK S100 / S100P / S600 板上运行。只有 `status.h` 不需要 BPU，也不需要任何
hobot 库。

## 约定

- **命名空间** `bpurt`；OpenCV 辅助函数在 `bpurt::cv`。`bpurt::detail` 是内部实现。
- **错误** —— 一切失败都抛 `bpurt::Error`（`std::runtime_error` 的子类），消息里写明原因。没有返回码。
- **所有权** —— `Model`、`Buffer`、`Scratch` 由静态工厂函数创建，用 `std::shared_ptr` 持有；`Graph` 和
  `Stream` 是普通的不可拷贝对象。`Graph` 让它的 `Model` 保持存活；绑定让它的 `Buffer` 保持存活。
- **线程** —— `Graph` 不是线程安全的：同一时间只在一个线程里用它。别的图可以同时在别的线程里跑；共用
  一个 `Scratch` 的图轮流跑，用到 S600 片上 L2 内存的图（用 `max_l2m_size` 编译的文件）不管用哪个
  `Scratch` 也轮流跑。
- **CPU 缓存** —— CPU 访问 BPU 内存经过缓存，bpurt 不替你保持一致。CPU 写完、BPU 读之前要 *clean*
  （`Buffer::clean`，或 `RunOptions::clean_inputs`）；BPU 写完、CPU 读之前要 *invalidate*（`run()` 默认
  替输出做）。
- **不猜** —— 文件里有 bpurt 不认识的东西就在加载时拒绝，并给出原因（`GraphInfo::unsupported`）；不会
  猜着运行，也不会退回厂商的核。

## 完整示例

```cpp
#include <bpurt/bpurt.h>

#include <cstdio>
#include <cstring>

int main() try {
  // 能在这里跑吗？（不会加载进 BPU 内存）
  for (const bpurt::GraphInfo& gi : bpurt::Model::describe("model.hbm"))
    std::printf("%s: %s\n", gi.name.c_str(), gi.unsupported.empty() ? "能在本板运行" : gi.unsupported[0].c_str());

  auto model = bpurt::Model::open("model.hbm");
  bpurt::Graph g(model, model->graphNames()[0]);

  std::memcpy(g.inputData(0), data, g.input(0).byte_size);   // 图自己的输入缓冲
  bpurt::RunOptions o;
  o.clean_inputs = true;                                     // 输入是 CPU 写的
  g.run(o);                                                  // 输出已经 invalidate
  const float* out = static_cast<const float*>(g.outputData(0));
  std::printf("%.3f ms（BPU %.3f，CPU %.3f）\n", g.lastRun().total_ms, g.lastRun().bpu_ms, g.lastRun().cpu_ms);

  g.submit(o);         // 或者异步：第一个 BPU 段排进队列……
  prepareNextFrame();  // ……同时 CPU 做别的
  g.wait();            // 做完这次运行剩下的部分；输出已经 invalidate
} catch (const bpurt::Error& e) {
  std::fprintf(stderr, "bpurt: %s\n", e.what());
  return 1;
}
```

---

## 版本

`bpurt/runtime.h`、`bpurt/version.h`（CMake 生成）

```cpp
const char* version();   // 运行时加载的库的版本，"major.minor.patch"

#define BPURT_VERSION        "0.3.0"   // 程序编译时对着的版本
#define BPURT_VERSION_MAJOR  0
#define BPURT_VERSION_MINOR  3
#define BPURT_VERSION_PATCH  0
```

`version()` 是运行时实际加载的库，可能比程序编译时的 `BPURT_VERSION` 新。

## 错误与元素类型

`bpurt/runtime.h`

```cpp
class Error : public std::runtime_error { using std::runtime_error::runtime_error; };

enum class DType : uint8_t { Unknown, S4x2, S8, U8, Bool, S16, U16, F16, S32, U32, F32, S64, U64, F64 };
size_t dtypeSize(DType t);       // 每个元素的字节数（S4x2：一个字节存两个）；Unknown 为 0
const char* dtypeName(DType t);  // "s4x2"、"s8"、"u8"、"bool"、"s16"、"u16"、"f16"、"s32"、"u32"、
                                 // "f32"、"s64"、"u64"、"f64"；"unknown"
```

## TensorInfo

`bpurt/runtime.h` —— 图的一个输入或输出。

| 字段 | 类型 | 含义 |
|---|---|---|
| `name` | `std::string` | 张量的名字 |
| `dtype` | `DType` | 元素类型 |
| `dims` | `std::vector<int64_t>` | 形状 |
| `strides` | `std::vector<int64_t>` | 每一维相邻两个下标之间的字节数；`-1` 表示由调用方在运行时给（图像平面的行距和 batch 行距，见[图像输入](#图像输入)） |
| `byte_size` | `uint64_t` | 类型给出的张量大小：从第一个元素到最后一个元素末尾，向上取整（见过的文件里取到 256 字节），但不超出它的内存空间 |
| `buffer_size` | `uint64_t` | 绑定到这个张量的缓冲至少要有的字节数（运行时给行距的，按允许的最紧行距算） |
| `offset` | `uint64_t` | 张量在这个缓冲里的起点 |
| `alignment` | `uint64_t` | 绑定的内存（缓冲 + 绑定偏移）必须从哪个边界开始，由文件规定；运行时给的行距也必须是它的倍数 |
| `scales` | `std::vector<float>` | 量化：`real = scale * (stored - zero_point)` |
| `zero_points` | `std::vector<int32_t>` | |
| `quant_axis` | `int` | 多个 scale 时它们所沿的轴；只有一个时为 `-1` |

值按原样存储时 `scales` 为空（所有 `hb_compile` 模型）。厂商 LLM 工具链产出的 LLM 图在它的 s16 输入、
缓存和 logits 上每个张量带一个 scale（零点为 0），与 libdnn 的描述一致。量化方式 bpurt 解不出来的张量
会被拒绝，而不是给出错误的描述。

## GraphInfo

`bpurt/runtime.h` —— 一张图，以及 bpurt 能不能在这里运行它。

| 字段 | 类型 | 含义 |
|---|---|---|
| `name` | `std::string` | |
| `inputs`、`outputs` | `std::vector<TensorInfo>` | 按顺序 |
| `bpu_nodes`、`cpu_nodes` | `size_t` | 在 BPU 上、在 CPU 上运行的节点数 |
| `bpu_tasks` | `size_t` | libbpu 任务数（编给多个核的节点每个核一个） |
| `cores` | `size_t` | 图编译时面向的 BPU 核数 |
| `temporary_bytes` | `uint64_t` | 节点私有的临时内存（节点之间共用） |
| `intermediate_bytes` | `uint64_t` | 在 BPU 节点和 CPU 节点之间传递的张量 |
| `cpu_ops` | `std::vector<std::string>` | 用到的 CPU 算子（去重），如 `"native::MatMul"` |
| `unsupported` | `std::vector<std::string>` | bpurt 不能在这里运行它的原因；为空表示能 |
| `description` | `std::string` | 工具链嵌入的 JSON，常为空 |

## Buffer

`bpurt/runtime.h` —— BPU 内存，已为设备映射好。创建时清零、缓存是干净的。不可拷贝，用
`std::shared_ptr` 持有。

```cpp
static std::shared_ptr<Buffer> create(uint64_t size);
static std::shared_ptr<Buffer> wrap(ExternalMemory memory);
static std::shared_ptr<Buffer> containing(const void* p, uint64_t* offset = nullptr);

void* data() const;
uint64_t size() const;
void clean(uint64_t offset = 0, uint64_t length = UINT64_MAX) const;       // CPU 写完，接下来 BPU 读
void invalidate(uint64_t offset = 0, uint64_t length = UINT64_MAX) const;  // BPU 写完，接下来 CPU 读
uint64_t deviceAddress() const;   // BPU 看到的 data()，用于诊断
```

- **`create(size)`** 通过 libbpu 分配。
- **`wrap(memory)`** 不拷贝地使用别的分配器拥有的内存：厂商 hb_mem 分配器给的任何内存 —— UCP 的
  `hbUCPMalloc*`、硬件解码器或相机的帧。在 Buffer 的生命期内，它按 CPU 地址为 BPU 映射，方式与厂商运行时
  映射这类内存相同；CPU 通过所有者的地址读写它。所有者要让内存一直存活到 `release` 被调用（或 Buffer 被
  销毁）。几个 Buffer 可以各自包住同一次分配的一部分（一帧的亮度平面和色度平面）。驱动不认识的内存（普通
  `malloc`）被拒绝：驱动映射不了时抛 `Error`。
- **`containing(p, &offset)`** —— 本进程里（由 `create()` 或 `wrap()` 创建的）内存包含 CPU 地址 `p` 的那个
  活着的 Buffer，以及 `p` 在其中的偏移；没有时返回 `nullptr`。以普通指针传来传去的内存 —— numpy 数组、
  `cv::Mat` —— 就这样不拷贝地绑给图。

Buffer 不能交给 libdnn。

```cpp
struct ExternalMemory {
  void* data = nullptr;   // 所有者那边第一个字节的 CPU 地址
  uint64_t size = 0;
  // 可选：对从 data 起的一段字节做缓存维护；不给时用驱动库自己的，它对已映射的 hb_mem 内存有效。
  // 所有者自己记账的（例如 hbUCPMemFlush），就给所有者的。
  std::function<void(uint64_t offset, uint64_t length)> clean, invalidate;
  std::function<void()> release;   // Buffer 没了、BPU 也不再引用这块内存之后调用一次
};
```

```cpp
// 来自 UCP 的内存，不拷贝地给图用（tests/compare.cc 的 --wrap 就是这样做的）。
auto* m = new hbUCPSysMem{};
hbUCPMallocCached(m, size, 0);
bpurt::ExternalMemory e;
e.data = m->virAddr;
e.size = size;
// hbUCPMemFlush 作用于整块分配；字节范围只是提示，可以忽略。
e.clean = [m](uint64_t, uint64_t) { hbUCPMemFlush(m, HB_SYS_MEM_CACHE_CLEAN); };
e.invalidate = [m](uint64_t, uint64_t) { hbUCPMemFlush(m, HB_SYS_MEM_CACHE_INVALIDATE); };
e.release = [m]() {
  hbUCPFree(m);
  delete m;
};
g.bindInput(0, bpurt::Buffer::wrap(std::move(e)));
```

## Scratch

`bpurt/runtime.h` —— 给不会同时运行的图存放中间数据和临时数据的内存。

```cpp
static std::shared_ptr<Scratch> create();
uint64_t size() const;   // 目前分配的字节数（第一次运行前为 0）
```

一个模型的图默认共用一个（`Model::scratch()`）；把同一个 Scratch 交给不同模型的图，就能跨模型共用。
它会长到挂在它上面的最大那张图的大小；用同一个 Scratch 的图轮流跑（`run()` 持有它的锁）。要让几张图
同时跑，就各给一个 Scratch。

## Model

`bpurt/runtime.h` —— 一个 `.hbm` 文件：解析好，拷进 BPU 内存并做完重定位。

```cpp
struct LoadOptions {
  uint64_t one_block_max = 1ull << 30;
};

static std::shared_ptr<Model> open(const std::string& path, const LoadOptions& options = {});
static std::vector<GraphInfo> describe(const std::string& path);
static std::string fileDescription(const std::string& path);

std::string description() const;
const std::string& path() const;
const std::string& march() const;      // "nash-m"、"nash-e"、"nash-p"
const std::string& toolkit() const;    // 生成这个文件的编译器版本
std::vector<std::string> graphNames() const;
GraphInfo info(const std::string& graph) const;
std::shared_ptr<Scratch> scratch() const;
uint64_t imageBytes() const;                 // 存放这个文件的 BPU 内存
std::vector<uint64_t> imageBlocks() const;   // 这些内存分成的块，字节数
```

- **`open()`** —— 每个进程对一个文件只加载一次：对已经打开的路径（按真实路径比较）调用 `open()` 返回同一个
  `Model`，并忽略 `options`。文件需要的 BPU 内存不超过 `one_block_max` 字节时作为一块加载；更大的分两块，
  常量和其余部分，这样没有哪一块比常量大很多（一块在主机侧占的地址范围会向上取整到 2 的幂）。`0`：总是
  一块。常量不能再拆 —— BPU 从同一个基址访问全部常量 —— 所以只有在有这么大的空闲块时模型才能加载。同一个
  文件里的图共用权重。有些图不能在本板运行的文件照样能打开，拒绝它们的是 `Graph`。
- **`describe()`** —— 不把文件加载进 BPU 内存，列出它的每张图，包括能否在本板运行。
- **`fileDescription()`** —— 文件自己的描述，即厂商运行时 `hbDNNGetHBMDesc` 返回的内容：厂商 LLM 工具链
  嵌在语言模型里的配置（JSON，可达数 MB）；没有描述的文件（所有 `hb_compile` 模型）返回 `""`。不加载
  文件就能读。`description()` 对已打开的模型给出同样的内容。
- **`info(graph)`** —— 文件里没有这个名字时抛 `Error`。

## 图的选项

`bpurt/runtime.h`

```cpp
enum class MatMulKernel {
  Stock,   // 与厂商运行时自己的核逐位相同（默认）
  Fused,   // 乘加融合、分块：更快，不逐位相同；与 BLLM 的 CPU 插件算法相同
};

constexpr uint32_t kAnyCore = 0xffffffffu;

struct GraphOptions {
  std::shared_ptr<Scratch> scratch;   // nullptr：用模型自己的
  int cpu_threads = 0;
  uint32_t priority = 0;
  uint32_t core = 0;
  int timeout_ms = 60000;             // 每个 BPU 段
  MatMulKernel matmul = MatMulKernel::Stock;
};

struct RunOptions {
  bool clean_inputs = false;
  bool invalidate_outputs = true;
  std::vector<size_t> invalidate;     // 配合 invalidate_outputs：只 invalidate 这些输出；为空：全部
  int timeout_ms = 0;                 // 本次运行每个 BPU 段的超时；0：用 GraphOptions::timeout_ms
};

struct RunStats {
  double total_ms = 0, bpu_ms = 0, cpu_ms = 0;
  size_t bpu_segments = 0, cpu_regions = 0;
  uint32_t core = 0;                  // 图里单核 BPU 节点在哪个核上跑
};
```

- **`cpu_threads`** —— CPU 节点的线程数，含调用线程（最多 16）。`0`：设了 `BPURT_CPU_THREADS` 就用它，
  否则按 CPU 核数（不到 3 核用 1，不到 12 核用 2，否则 4）。
- **`priority`** —— libbpu 任务优先级，见 `Graph::setPriority()`。
- **`core`** —— 在多核板子上（S600：0..3），编给单核的图在哪个核上跑；别的板子上为 0。要同时用几个核，
  就每个核建一个 Graph，各配一个 Scratch，在不同线程或流里跑。编给多个核的图总是在 0..n-1 号核上跑。
  **`kAnyCore`**：每次运行去本进程排队运行最少的那个核（并列时轮流；图为每个核各备一套任务）；几张这样
  的图各配一个 Scratch，从多个线程或流里跑，就会自己分摊到各个核上。只有一个核的板子上等同于 0。
- **`matmul`** —— f32 `native::MatMul` CPU 节点的算法。`Stock`：每个输出是按 k 的顺序对舍入后的乘积求和，
  向量化只跨输出，所以顺序与厂商的相同。`Fused`：乘加融合、分块 —— 更快，精度不差，但与厂商的核不逐位
  相同；它就是 BLLM 给厂商运行时的 CPU 插件所算的，所以这样跑的图与装了那个插件的厂商运行时一致。
- **`clean_inputs`** 在运行前把每个输入（整个绑定范围）的 CPU 缓存写回。生产者已经写回过、或者输入是
  BPU 写的，就关掉它。
- **`invalidate`** —— CPU 从不读的输出（从一张图传给下一张的缓存）不需要 invalidate。

## Graph

`bpurt/runtime.h` —— 模型里的一张图，可以运行。任务描述符在构造函数里建好；libbpu 任务在 `prepare()`
或第一次 `run()` 时配置。不可拷贝，不是线程安全的。

```cpp
Graph(std::shared_ptr<Model> model, const std::string& name, GraphOptions options = {});
```

`info().unsupported` 不为空时抛 `Error` 并列出原因；`core` 是板上没有的核时也抛。

**张量**

```cpp
const GraphInfo& info() const;
size_t numInputs() const;
size_t numOutputs() const;
const TensorInfo& input(size_t i) const;     // 下标越界时抛 Error
const TensorInfo& output(size_t i) const;
int inputIndex(const std::string& name) const;    // 没有时为 -1
int outputIndex(const std::string& name) const;
```

**内存**

```cpp
std::shared_ptr<Buffer> inputBuffer(size_t i);
std::shared_ptr<Buffer> outputBuffer(size_t i);
void* inputData(size_t i);    // 缓冲 + 绑定偏移 + 张量偏移
void* outputData(size_t i);
void bindInput(size_t i, std::shared_ptr<Buffer> buffer, uint64_t offset = 0);
void bindOutput(size_t i, std::shared_ptr<Buffer> buffer, uint64_t offset = 0);
```

张量还没绑缓冲时，图在第一次调用这些函数或 `run()` 时自己分配一个。`bindInput` / `bindOutput` 从
`offset` 起绑定 `buffer`；从那里起它至少要有 `TensorInfo::buffer_size` 个字节，而且缓冲 + 偏移要落在
`TensorInfo::alignment` 上（否则抛 `Error`）。绑定在下一次 `run()` 时生效，那次运行只改受影响的任务
描述符。输出不能与这张图的任何其他绑定重叠（在那次运行时检查）；输入之间可以共用内存。同一个 Buffer
可以绑到一张图的输出和另一张图的输入 —— LLM 的 decode 和 prefill 就是这样交换缓存的。

**运行**

```cpp
void prepare();                              // 现在就配置 libbpu 任务
void run(const RunOptions& options = {});   // submit() 再 wait()
void submit(const RunOptions& options = {});
void wait();
bool pending() const;                        // 已经 submit、还没 wait
const RunStats& lastRun() const;
```

`run()` 运行一次，完成后返回；输入必须已经 clean（或设了 `clean_inputs`）。`submit()` 启动一次运行就
返回：图的第一个 BPU 段排进队列，`wait()` 做剩下的 —— CPU 节点和后续 BPU 段 —— 然后 invalidate 输出。
只有一个 BPU 段的图（大多数视觉模型）在调用方做别的事时就整个跑完了。`wait()` 返回之前，图的缓冲归 BPU，
同一个 Scratch 上的其他图要等。`wait()` 可以在与 `submit()` 不同的线程里调用，但不能与这张图上的任何
其他调用同时进行。

以下情况抛 `Error`：BPU 段失败或超时；连续两次 `submit()` 而中间没有 `wait()`；没有 `submit()` 就
`wait()`；有运行进行中时 `prepare()`；CPU 节点的数据要求做厂商的核会越界读写的事（索引越界）。

**运行失败之后**

```cpp
void reset();
bool broken() const;
```

一次运行在 BPU 上失败（超时、BPU 没完成某个任务）会取消它的任务；在 `reset()` 之前，图拒绝再跑
（`broken()` 为真）。`reset()` 释放被取消的任务，下一次运行用同样的描述符建新任务。缓冲和绑定都保留；
输出里是失败的那次留下的内容。不能在有运行进行中时调用。

```cpp
bpurt::RunOptions o;
o.timeout_ms = 50;
try {
  g.run(o);
} catch (const bpurt::Error&) {
  if (g.broken()) g.reset();   // 不用重建图
}
```

**优先级**

```cpp
void setPriority(uint32_t priority);
uint32_t priority() const;
```

libbpu 任务优先级，从下一次 `run()` 起生效：0 最低，值大的先从队列里取。驱动有 8 级，硬件有 3 级，所以
在 BPU 内部大于 2 的值不会超过 2。编给多个核的节点，只要属于用不同 Scratch 的图、优先级相同，就可以同时
在 BPU 上；优先级不同的那个要等本进程没有这样的节点在跑，并且永远不会超过它们（两个这样的节点以不同优先级
交叠时，可能互相永远等下去）。

## 图像输入

`bpurt/runtime.h`

```cpp
void setInputStrides(size_t i, const std::vector<int64_t>& strides);
std::vector<int64_t> inputStrides(size_t i) const;
```

编给 NV12 的图把亮度平面 `[1, H, W, 1]` 和色度平面 `[1, H/2, W/2, 2]`（`u8`）作为两个输入，它们的行距
和 batch 行距留给调用方（`TensorInfo::strides` 里是 `-1`），这样解码器或相机把帧放在哪儿就能直接在哪儿
用：两个平面放在一个 Buffer 里（色度输入绑在亮度平面大小的偏移处），行按生产者的 pitch 填充。

给出全部行距，从最外层开始，例如 `{pitch * H, pitch, 1, 1}` 和 `{uv_pitch * H / 2, uv_pitch, 2, 1}`。
规则与厂商运行时相同：

- 给出的每个行距都是 `TensorInfo::alignment` 的倍数（S100 / S100P 的文件是 32 字节，S600 的是 64）；
- 行距至少是一行的字节数，至多 4 MiB（试过的最大值）；
- batch 行距至少是行数 × 行距（比厂商运行时严：它接受比平面实际跨度小的值）；
- 绑定的内存从这样的边界起要有 batch 行距 × batch 个字节。

没设过时，输入用最紧的行距（一行的字节数向上取整到对齐）。违反规则的行距抛 `Error`。下一次 `run()` 时
生效，那次运行只改任务描述符里这个平面的大小和行距寄存器，并检查绑定的缓冲够不够大（图自己分配的缓冲，
按它分配之前设的行距算大小）。行距固定的输入只接受它本来的行距。填充部分从来不读：像素相同，输出就与
行距无关。`inputStrides(i)` 返回第 `i` 个输入运行时用的行距。

```cpp
// 解码器给的 NV12 帧：两个平面在同一次分配里，每行填充到 pitch。
auto frame = bpurt::Buffer::wrap(ext);                     // 见 Buffer::wrap
g.setInputStrides(0, {pitch * H, pitch, 1, 1});
g.setInputStrides(1, {pitch * H / 2, pitch, 2, 1});
g.bindInput(0, frame, 0);
g.bindInput(1, frame, pitch * H);                          // 色度紧跟在亮度后面
g.run();                                                   // 解码器写的内容已经在内存里
```

## 进程级函数

`bpurt/runtime.h`

```cpp
uint32_t priorityFromUcp(int ucp_priority);   // hobot UCP 优先级（0..255）对应的 libbpu 优先级
uint64_t allocatedBytes();                    // bpurt 当前持有的 BPU 内存
void shutdown();
```

- **`priorityFromUcp`** 与 libdnn 的映射相同：255 → 2，254 → 1，更低的 → 0。
- **`allocatedBytes`** 包括模型、缓冲、scratch 和描述符。
- **`shutdown`** 释放 bpurt 持有的全部 libbpu 资源 —— 任务、内存、核句柄。进程退出时（`std::atexit`）它
  自动执行，驱动从不需要替 bpurt 收拾；之后仍然活着的对象不能再用。被信号杀掉的进程跳过 `atexit`，把
  释放留给驱动，驱动能处理好。在 RDK S100P 上，于带 SPU 调用的任务进行中用 `SIGKILL` 或 `SIGTERM` 杀进程，
  bpurt 和 libdnn 下一共杀了 38 次，没有一次留下 BPU 内存、电源状态或变慢的问题，下一个进程也都运行正确。
  把信号变成正常退出仍是更整洁的做法（例如 `SIGTERM` 处理函数设一个标志，主循环检查它）。

---

## 流和事件

`bpurt/stream.h` —— 给 BPU 和 CPU 排队的异步工作，按顺序执行，类似 CUDA stream。

`Stream` 是一个队列：主机往里放，流自己的线程按顺序取出来做 —— 图的启动、CPU 函数、事件的 record 和
wait。主机的每个调用都立即返回，所以 BPU 跑这一帧时主机可以准备下一帧。不同流上的工作并发执行：每个流
保持一次图运行在途，驱动把所有流的 BPU 任务排队（多核板子上排到空闲的核）。事件用来在流之间排先后和
计时。

```cpp
struct Binding {                 // 一次启动的一个输入或输出用的缓冲
  size_t index = 0;
  std::shared_ptr<Buffer> buffer;
  uint64_t offset = 0;
};

struct LaunchArgs {              // 在流的线程里、按顺序、运行之前应用
  std::vector<Binding> inputs, outputs;
  std::vector<std::pair<size_t, std::vector<int64_t>>> strides;   // 图像输入，按下标
  RunOptions run;                // 例如 CPU 刚写过的输入要设 run.clean_inputs
};

struct StreamOptions {
  int priority = -1;             // 在这里启动的每张图用的 libbpu 优先级；-1：用图自己的
  std::string name;              // 用于消息
};

class Stream {
 public:
  explicit Stream(StreamOptions options = {});
  ~Stream();                                   // 先做完排队的工作；没人取走的失败就丢掉
  void launch(Graph& graph, LaunchArgs args = {});
  void host(std::function<void()> fn);
  void record(Event& event);
  void wait(const Event& event);
  void synchronize();
  bool query() const;
  const std::string& name() const;
};

class Event {
 public:
  Event();
  bool query() const;
  void synchronize() const;
  bool failed() const;
  static double elapsedMs(const Event& start, const Event& end);
};
```

| 调用 | 含义 |
|---|---|
| `launch(graph, args)` | 在前面排队的工作之后运行 `graph`，运行前先应用 `args` —— 所以同一张图连续几次启动可以各用各的缓冲 |
| `host(fn)` | 在前面排队的工作之后，在流的线程里执行 `fn`。它抛出的异常让流失败。它可以往这个或别的流排更多工作，但不能等这个流本身 |
| `record(event)` | 前面排队的工作做完时，`event` 完成 |
| `wait(event)` | 让之后排队的工作等到 `event`（按最后一次 record，可以在任何流上）完成；还没 record 过的不用等 |
| `synchronize()` | 阻塞到排队的工作全部做完；重新抛出上次调用以来的第一个失败 |
| `query()` | 排队的工作都做完了吗？ |
| `Event::query()` | 流走到这个事件最后一次 `record()` 的位置了吗？从没 record 过的 Event 算已完成 |
| `Event::synchronize()` | 阻塞到走到为止；它之前的工作失败了就抛 `Error` |
| `Event::failed()` | 它之前的工作失败了吗？（完成之前一直是 false） |
| `Event::elapsedMs(a, b)` | 两个已完成事件之间的毫秒数，按各自被走到时的主机时钟；任何一个没 record 或还没走到时抛 `Error` |

`Event` 的拷贝共享同一个事件。

规则：

- 在流上启动的图，在这次启动完成之前归这个流：在那之前不要调用它的任何函数，也不要把它启动到别的流上
  （等一个在启动之后 record 的事件，或者 synchronize 这个流）。Graph 本身要比它的各次启动活得久；
  `LaunchArgs` 里传的缓冲由流保持存活。
- 共用一个 Scratch 的图（默认同一个模型的图）即使在不同流上也轮流跑；要让它们同时跑就各给一个 Scratch。
- 先写输入，再 `clean()` 它（或设 `RunOptions::clean_inputs`），然后读它的那次启动才运行。输出按
  `RunOptions` 的规定 invalidate。
- 失败会粘住：一次启动或一个 host 函数抛出后，流跳过之后的启动和 host 函数，把它 record 的事件标为失败，
  `synchronize()` 重新抛出第一个失败 —— 之后流恢复可用。等待一个失败事件的流也会失败。

```cpp
// 同一张图的两份拷贝，各有自己的 Scratch 和流：它们的运行互相重叠。
bpurt::GraphOptions oa, ob;
oa.scratch = bpurt::Scratch::create();
ob.scratch = bpurt::Scratch::create();
bpurt::Graph a(model, name, oa), b(model, name, ob);
bpurt::Stream sa({-1, "even"}), sb({-1, "odd"});

bpurt::Event start, bDone, end;
sa.record(start);
for (size_t k = 0; k < frames.size(); ++k) {   // 每一帧有自己的输入、输出 Buffer
  bpurt::LaunchArgs args;
  args.inputs = {{0, frames[k].in}};
  args.outputs = {{0, frames[k].out}};
  args.run.clean_inputs = true;               // frames[k].in 是 CPU 填的
  if (k % 2) sb.launch(b, args);
  else sa.launch(a, args);
}
sb.record(bDone);
sa.wait(bDone);                                // sb 也做完了，sa 才继续
sa.record(end);
sb.synchronize();
sa.synchronize();                              // sb 失败时，通过 bDone 让 sa 也失败
double ms = bpurt::Event::elapsedMs(start, end);
```

## 设备

`bpurt/stream.h`

```cpp
struct DeviceInfo {
  std::string board;                 // 设备树里的型号名，如 "... RDK S100P ..."
  uint32_t cores = 0;                // BPU 核数
  std::vector<std::string> marches;  // bpurt 在这里能跑的代码：{"nash-m", "nash-e"} 或 {"nash-p"}
};
DeviceInfo device();
```

---

## BPU 内存与负载

`bpurt/status.h` —— 只读文件：不分配内存，不提交任务。这个头文件和它背后的代码只依赖 C++ 标准库，所以
只看 BPU 的工具不需要 hobot SDK 就能构建（`bputop` 不链接别的东西）。

```cpp
struct IonRegion { std::string name; uint64_t size = 0; };   // "ion_carveout"、"ion_cma"……

struct BpuMemoryUser {
  int pid = 0;
  std::string name;       // /proc/<pid>/comm
  std::string user;       // 登录名，或数字形式的 uid
  uint64_t bytes = 0;     // 这个进程持有的 ION 缓冲；共享的按全额算
  uint32_t buffers = 0;
  bool uses_bpu = false;  // 打开了 BPU 设备：它提交工作，而不只是持有内存
};

struct BpuMemory {
  std::vector<IonRegion> regions;   // 每个 ION 区，按设备树顺序
  uint64_t capacity = 0;            // BPU 内存来自的那些区（不含片上 SRAM）
  uint64_t largest_region = 0;      // 一次分配不能跨区的板子（S600）上，能加载的最大的图
  bool spans_regions = false;       // 一次分配可以由几个区拼成（S100 / S100P）
  uint64_t used = 0;                // users 里的进程持有的量，每个缓冲只算一次
  uint64_t free = 0;                // capacity - used（是上限）
  std::vector<BpuMemoryUser> users; // 从大到小
  bool complete = false;            // 每个进程都查到了（以 root 运行时为真）
};

BpuMemory bpuMemory(const std::string& proc = "/proc", const std::string& device_tree = "/proc/device-tree");
uint64_t bpuMemoryOf(int pid, const std::string& proc = "/proc");
```

每个 BPU 缓冲 —— 模型的权重、运行时的输入、输出和 scratch —— 都是一个 ION 缓冲，内核把进程持有的每个
缓冲作为 dma-buf 显示在 `/proc/<pid>/fdinfo` 里（大小、导出者 `ion`），映射着的还会出现在
`/proc/<pid>/maps` 里。把这些加起来、每个缓冲只算一次，不分配任何东西就得到了用量。另一种办法 —— 一直
分配到没有为止 —— 会让别的进程同时分配失败，而 ION 在跨区分配失败时的出错路径可能让内核崩溃。看不到的：
内核驱动自己持有的缓冲（相机和编解码流水线会在内核里分配一些），以及 —— 不是 root 时 —— 别的用户的进程；
所以 `free` 是上限。`bpuMemory()` 很便宜（几百个进程时几毫秒），任何时候、在任何进程里调用都安全。
`bpuMemoryOf(pid)` 对进程自己是精确的：一个模型占了多少，就是加载前后之差。路径参数供测试用。

```cpp
struct BpuCore {
  int index = 0;
  int load = -1;          // 忙的百分比，驱动按大约最近一秒平均
  int queue_free = -1;    // 核的硬件队列里的空位
  std::string power;      // "active" 或 "suspended"
  uint64_t freq = 0;      // 调频器最近设定的频率，Hz
  uint64_t min_freq = 0, max_freq = 0;
  std::string governor;   // "performance"、"simple_ondemand"……
};

struct BpuStatus {
  std::string board;      // /proc/device-tree/model
  int load = -1;          // 所有核，百分比
  std::vector<BpuCore> cores;
  double temp_c;          // BPU 的温度传感器，摄氏度（没有时为 NaN）
};

BpuStatus bpuStatus(const std::string& sys = "/sys", const std::string& device_tree = "/proc/device-tree");
```

`bpuStatus()` 从 sysfs 读 BPU 的负载和时钟：板子没给的为 `-1` / `0` / `""` / NaN。只用那些在驱动锁下读
一个计数器的属性；会遍历驱动的任务或用户列表、查询固件、或为读时钟而唤醒 BPU 的属性一概不碰。

## 时间线

`bpurt/trace.h` —— 什么在哪里运行，Chrome trace 事件格式：用 Perfetto（ui.perfetto.dev）或
chrome://tracing 打开。

```cpp
void traceStart(const std::string& path);   // 正在进行的记录先写出
void traceStop();                           // 写出并停止；没在记录时什么也不做；
                                            // 文件写不了时抛 Error
bool tracing();
```

设 `BPURT_TRACE=<file.json>` 记录整个进程（退出时写出），或者在关心的那段前后调用 `traceStart()` /
`traceStop()`。记录的内容：

- 每次图运行，在完成它的线程上，从 `submit()` 到 `wait()` 结束；
- 每个 BPU 节点，从提交到完成，每个 BPU 核一条轨（编给多个核的节点在每条上都出现）；
- BPU 段之间每段 CPU 节点的运行，在跑它的线程上，按算子名标注；
- 流的 host 函数，以及流等待事件花的时间。

BPU 的时间是主机看到的时间：包括在核上排在别的工作后面的那段。记满 `BPURT_TRACE_MAX` 个事件（默认
2,000,000）后停止，并在文件里注明。关掉时每一步只多一次 relaxed 原子读。

---

## OpenCV

`bpurt/opencv.h` —— 像素就是 BPU 内存的 `cv::Mat` 图像，OpenCV 原地写，图读同样的字节，两者之间没有拷贝
（类似不用上传的 `cv::cuda::GpuMat`）。只有头文件；在 OpenCV 的 core 头文件之后包含它。bpurt 本身不链接
OpenCV。OpenCV 4 和 5 都可以。

```cpp
namespace bpurt::cv {
::cv::MatAllocator* allocator();
::cv::Mat mat(int rows, int cols, int type);
::cv::Mat matFor(const TensorInfo& t);
std::pair<std::shared_ptr<Buffer>, uint64_t> bufferOf(const ::cv::Mat& m);
void bindInput(Graph& g, size_t i, const ::cv::Mat& m);
void bindOutput(Graph& g, size_t i, const ::cv::Mat& m);
void clean(const ::cv::Mat& m);
void invalidate(const ::cv::Mat& m);
}
```

| 函数 | 含义 |
|---|---|
| `allocator()` | Mat 都在 BPU 内存里的那个 `cv::MatAllocator`（每块内存由一个 Buffer 持有，随共享它的最后一个 Mat 释放）。每个进程一个，从不销毁。`cv::Mat::setDefaultAllocator(bpurt::cv::allocator())` 后每个新建的 Mat 都是这样的，比如 `cv::resize` 的输出 |
| `mat(rows, cols, type)` | BPU 内存里一个 `rows × cols`、类型为 `type`（`CV_8UC3`……）的 Mat，行紧排 |
| `matFor(t)` | 按图的某个张量的布局在 BPU 内存里建 Mat：图像张量 `[1, H, W, C]`（或 `[H, W, C]`、`[H, W]`）变成 `H × W`、C 通道、行距就是张量自己行距的 Mat，可以原样绑到这个张量上。运行时给行距的张量用最紧的行。张量不是图像、或像素与通道不是紧排的时抛 `Error` |
| `bufferOf(m)` | Mat 的像素所在的 Buffer，以及它第一个像素的偏移（ROI 也行）；Mat 在普通内存里、或超出所在缓冲时抛 `Error` |
| `bindInput(g, i, m)`、`bindOutput(g, i, m)` | 把 BPU 内存里的 Mat 不拷贝地绑到第 `i` 个张量上。形状、元素类型和布局必须是张量的；张量运行时才给的行距从 Mat 的 step 取（仅输入） |
| `clean(m)` | 把 Mat 像素上的 CPU 缓存写回（CPU 写完之后） |
| `invalidate(m)` | 丢掉 Mat 像素上的 CPU 缓存行（BPU 写完之后） |

BPU 内存里的 Mat 的视图（ROI、行）共用它的内存；`bufferOf()` 对其中任何一个都能找回它。`Graph::run` 按
`RunOptions` 替绑在图上的张量做 clean 和 invalidate。

```cpp
#include <opencv2/imgproc.hpp>
#include <bpurt/opencv.h>

cv::Mat in = bpurt::cv::matFor(g.input(0));   // 输入自己的布局，含填充
cv::resize(frame, in, in.size());             // OpenCV 直接写 BPU 内存
bpurt::cv::bindInput(g, 0, in);               // 图读这些字节
bpurt::RunOptions o;
o.clean_inputs = true;                        // 先把 CPU 缓存写回
g.run(o);

// 亮度平面是更宽的帧里的一个 ROI（每行 W + 64 字节，是对齐的倍数）：
// 运行时给的行距从 Mat 的 step 取。
cv::Mat wide = bpurt::cv::mat(H, W + 64, CV_8UC1);
bpurt::cv::bindInput(g, 0, wide(cv::Rect(0, 0, W, H)));
```

## BPU 上的矩阵乘（ops.h）

`bpurt/ops.h` —— `bpurt::ops`，一个小 BLAS：在 BPU 的张量引擎上做 int8 矩阵乘，结果的每个元素都是精确的
int32 和。板上没有编译器，所以 BPU 这一半是离线编好的一包 tile 图（`gemm_<march>.hbm`，装在
`<prefix>/share/bpurt/ops`）；任意尺寸都靠切块完成，BPU 赢不了的尺寸在 CPU 上算。

```cpp
namespace bpurt::ops {
enum class Device { Auto, Bpu, Cpu };
struct GemmOptions { Device device = Device::Auto; int cpu_threads = 0; };

void gemmS8S32(int64_t M, int64_t N, int64_t K, const int8_t* A, int64_t lda,
               const int8_t* B, int64_t ldb, int32_t* C, int64_t ldc, const GemmOptions& o = {});

struct GemmReport { Device device; std::string tile; int64_t launches;
                    double estimate_ms, total_ms, bpu_ms, stage_ms, store_ms, wait_ms; };
const GemmReport& lastGemm();            // 本线程上一次调用做了什么

struct GemmKernels { bool found; std::string path, march, why_not; uint64_t bytes;
                     struct Tile { std::string graph; int64_t m, k, n; double ms; };
                     std::vector<Tile> tiles; };
const GemmKernels& gemmKernels();        // 核包，第一次用到时加载

struct GemmEstimate { double bpu_ms, cpu_ms; std::string tile; int64_t launches; };
GemmEstimate estimateGemm(int64_t M, int64_t N, int64_t K, int cpu_threads = 0);

void releaseGemmBuffers();               // 释放调用之间保留的 BPU 内存
}
```

| | |
|---|---|
| `gemmS8S32` | `C[m][n] = Σ_k A[m][k] · B[k][n]`，行主序，行距以元素计（`lda ≥ K`、`ldb ≥ N`、`ldc ≥ N`）。K 不超过 131071 时精确；超过时两种设备都按 2^32 取模回绕。M、N、K 可以是任意 ≥ 0 的值，任意对齐，普通内存或 BPU 内存都行；C 不能与 A、B 重叠。线程安全：用 BPU 的调用轮流进行。尺寸为负、行距小于一行、或没有核包时指定 `Device::Bpu`，抛出 `Error` |
| `GemmOptions::device` | `Auto`：估计更快的那个设备（没有核包时是 CPU）。`Bpu` / `Cpu`：指定的那个 |
| `GemmOptions::cpu_threads` | CPU 核以及 BPU tile 前后拷贝用的线程数，含调用线程；0：取 `BPURT_CPU_THREADS`，否则用本进程能用的所有核（最多 16 个） |
| `lastGemm()` | 在哪里跑的、用的 tile 图和运行次数、估计值，以及时间花在哪里：`stage_ms` 把 A、B 拷进 BPU 内存，`store_ms` 把算完的 tile 拷进 C，`wait_ms` 无事可做地等 BPU |
| `gemmKernels()` | 核包：依次在 `$BPURT_OPS_DIR`、`<libdir>/../share/bpurt/ops` 里找本板能跑的 march 的 `gemm_<march>.hbm`，以及每个 tile 在打包时测得的单次耗时。找不到时 `why_not` 说明找过什么 |
| `estimateGemm()` | `Auto` 据以选择的估计，不实际运行（没有核包时 `bpu_ms` 为无穷大） |

一次调用在 BPU 上怎么跑：整个调用选定一种 tile 形状 `Tm × Kc × Tn`；C 切成 `Tm × Tn` 的块，K 切成每段
`Kc`（最后一段用能装下剩余部分的最小 tile）。A 的每个行块、B 的每个列块在第一次被读到之前才拷进 BPU 内存
（补零），这时 BPU 正在算前一个 tile；同时有两个 tile 在跑，一个在算时 CPU 把前一个拷进 C，并加到 K 前面
各段已经留下的结果上。核包里有 32 个 tile：边长 2048、1024、512 的方块，矮宽型（128 和 256 行 × 2048
列），高窄型（2048 行 × 128 和 256 列），每种都有一串 K，最大 8192。

```cpp
#include <bpurt/ops.h>

std::vector<int8_t> A(M * K), B(K * N);
std::vector<int32_t> C(M * N);
bpurt::ops::gemmS8S32(M, N, K, A.data(), K, B.data(), N, C.data(), N);
auto& r = bpurt::ops::lastGemm();   // r.device、r.tile、r.total_ms……
```

只用于 RDK S100 / S100P。S600 的张量引擎在和超过 2^16 之后只保留约 16 位有效数字（s32 和 f32 输出实测
都是如此），给不出精确的 int32 和；在 S600 上 `gemmS8S32` 在 CPU 核上跑。

## hbDNN 张量属性

`bpurt/dnn_compat.h` —— 用厂商的 `hbDNNTensorProperties` 形式描述 bpurt 的张量。对着 libdnn 写的代码从
这个结构体里读形状、行距和 scale；这个头文件按 libdnn 描述同一个张量的方式，从 `TensorInfo` 填好它，这样
这类代码换运行时不用重写张量处理。只有头文件；只需要厂商头文件里的结构体定义（`<hobot/dnn/hb_dnn.h>`）：
这里既不调用也不链接 libdnn。

```cpp
int32_t dnnTensorType(DType t);   // HB_DNN_TENSOR_TYPE_*；S4x2 和 Unknown 抛 Error
void fillDnnProperties(const TensorInfo& t, hbDNNTensorProperties* p);
```

`fillDnnProperties` 填 `validShape`、`stride`、`tensorType`、`alignedByteSize`（`buffer_size`；行距运行时
给的为 `-1`，libdnn 也让大小保持未定）和量化信息（`NONE`，或 `SCALE` 加 `quantizeAxis` 和 scale、零点数组）。
`t` 有 scale 时，`p->scale` 指向 `t` 的内部，所以 `t` 要比 `p` 活得久。维数超过 hbDNN 能容纳的张量抛
`Error`。

---

## 环境变量

| 变量 | 作用 |
|---|---|
| `BPURT_TRACE=file.json` | 记录整个进程；退出时写出文件 |
| `BPURT_TRACE_MAX=n` | 一次记录最多的事件数（默认 2,000,000） |
| `BPURT_CPU_THREADS=n` | `GraphOptions::cpu_threads` 为 0 时 CPU 节点的线程数（最多 16）；`GemmOptions::cpu_threads` 为 0 时也用于 `bpurt::ops` |
| `BPURT_OPS_DIR=dir` | `bpurt::ops` 先在这里找核包（`gemm_<march>.hbm`），再找 `<libdir>/../share/bpurt/ops` |
| `BPURT_REFUSE=a.hbm:b.hbm` | 把列出的文件（按真实路径比较）当作不能运行，原因写 "listed in BPURT_REFUSE"：这样任何模型都能用来测试程序在 bpurt 不能跑某个文件时的退路（比如退回厂商运行时） |
| `BPURT_TASK_RING=1` | 每张图只占每个核一个 BPU 任务，提交每个节点时再把它指向该节点的描述符，而不是每个节点每个核一个：全板 1022 个任务 ID 占得少（所有进程共用，libdnn 每次运行要占一张图的全部），每个节点每个核多约 9 µs。不设时，任务 ID 不够的图会自己改用这种方式 |

## 命令行工具

两者都随库安装；见 [README](../README.md#用法)。

```
bpurt-run info <model.hbm>
bpurt-run perf <model.hbm> [--graph NAME] [--iters N] [--warmup N] [--cores K [--any]] [--threads N] [--trace FILE]

bputop [-d SECONDS] [--once | --json] [--ascii] [--no-color]
```

- **`bpurt-run info`** 列出每张图：输入输出、BPU 和 CPU 节点、CPU 算子、bpurt 能否在这里运行（不能时说明
  原因），不把文件加载进 BPU 内存。
- **`bpurt-run perf`** 加载一张图，用随机输入运行：先测延迟，一次一个（min、中位数、平均、max；BPU 和 CPU
  的中位数），再测吞吐，在流上背靠背排队。多核板子上加 `--cores K` 时，编给单核的图跑 K 份，每核一份，
  各在自己的流上；加 `--any` 时不分核，每次运行去最闲的核（`kAnyCore`），并打印每个核分到的次数。默认
  100 次迭代、5 次预热。
- **`bputop`** —— 每个核的负载、时钟、温度、BPU 内存和占用它的进程，数据来自 `bpuStatus()` 和
  `bpuMemory()`。按键：`q` 退出，`s` 切换排序（内存 / CPU / pid），`+` / `-` 调刷新间隔，`h` 帮助。`-d` 设
  刷新间隔（0.1 到 60 秒，默认 1）；`--once` 以文本打印一次，`--json` 以 JSON 打印一次。用 `sudo` 运行才看
  得到所有进程的 BPU 内存。
