# bpurt Python API 参考

[English](API.md) | **简体中文**

`bpurt` Python 包的完整参考：C++ 库之上的 nanobind 模块 `bpurt._bpurt`，加上
[`python/bpurt/__init__.py`](../python/bpurt/__init__.py) 里的辅助函数。C++ 接口见
[`CPP_API.zh.md`](CPP_API.zh.md)（[`include/bpurt/`](../include/bpurt/) 下的头文件才是唯一权威）；
两边的名字一一对应（Python snake_case ⇄ C++ camelCase）。

- [安装](#安装) · [约定](#约定) · [第一个程序](#第一个程序)
- [模块属性](#模块属性)
- 模型与图：[Model](#model) · [GraphInfo](#graphinfo) · [TensorInfo](#tensorinfo) · [Graph](#graph)
- 内存：[Buffer](#buffer) · [Scratch](#scratch) · [BPU 内存里的数组](#bpu-内存里的数组)
- [图像输入](#图像输入运行时给行距)
- [流和事件](#流和事件) · [多核](#多核s600)
- [设备、内存与负载](#设备内存与负载) · [时间线](#时间线) · [优先级](#优先级) · [矩阵乘（bpurt.ops）](#矩阵乘bpurtops)
- [环境变量](#环境变量) · [Python 包没有的东西](#python-包没有的东西)

## 安装

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge bpurt
python -c "import bpurt; print(bpurt.__version__, bpurt.device())"
```

从源码构建时，在构建树里用 `PYTHONPATH=build/python`；装好以后在
`<prefix>/lib/pythonX.Y/site-packages/bpurt`。见 [README](../README.md#快速上手)。

凡是碰到 BPU 的调用都只能在 RDK S100 / S100P / S600 板上运行。`import bpurt` 需要板上的
`libbpu.so`（`/usr/hobot/lib`）。

## 约定

- **视图，不是拷贝。** `Graph.input(i)`、`Graph.output(i)` 和 `Buffer.numpy()` 都是直接指向 BPU
  内存的 numpy 数组，按张量自己的行距排布（含行填充）。每个视图都会让它所看的 Buffer 保持存活。
  行距不是整数个元素、或元素是打包的 4 位数（`s4x2`）的张量，显示为它全部字节的一维 `uint8` 数组。
- **CPU 缓存。** CPU 访问 BPU 内存经过缓存。CPU 写完、BPU 读之前要把缓存写回（*clean*）；BPU 写完、
  CPU 读之前要丢掉缓存行（*invalidate*）。`Graph.run()` 和 `Graph.submit()` 默认替绑在图上的张量做
  这两件事（`clean_inputs=True`、`invalidate_outputs=True`）—— 这一点与 C++ 不同，C++ 的
  `RunOptions::clean_inputs` 默认是 `false`。`Stream.launch()` 跟 C++ 一致：`clean_inputs=False`。
- **元素类型** 用 bpurt 的名字；`TensorInfo.dtype` 是下面这些字符串之一：

  | bpurt | numpy | bpurt | numpy |
  |---|---|---|---|
  | `u8` | `uint8` | `s32` | `int32` |
  | `s8` | `int8` | `u32` | `uint32` |
  | `bool` | `bool` | `f32` | `float32` |
  | `s16` | `int16` | `s64` | `int64` |
  | `u16` | `uint16` | `u64` | `uint64` |
  | `f16` | `float16` | `f64` | `float64` |
  | `s4x2` | —（一个字节存两个 4 位数） | | |

- **错误。** 运行时拒绝或失败的事情都抛 `bpurt.Error`（`Exception` 的子类），消息里写明原因。
  `__init__.py` 里的辅助函数遇到不能接受的数组抛 `ValueError`。
- **线程。** 等待 BPU 的调用会释放 GIL：`Model.open`、`Graph.prepare`、`Graph.run`、
  `Graph.submit`、`Graph.wait`、`Graph.reset`、`Event.synchronize`、`Stream.synchronize`、
  `Stream.close`。一个 `Graph` 不是线程安全的：同一时间只在一个线程里用它（别的图可以同时在别的
  线程里跑）。
- **生命周期。** `Graph` 让它的 `Model` 保持存活，绑定让它的 `Buffer` 保持存活，视图让它的 `Buffer`
  保持存活。

## 第一个程序

```python
import bpurt, numpy as np

for g in bpurt.Model.describe("model.hbm"):          # 这时还什么都没加载
    print(g.name, g.inputs, g.cpu_ops, g.unsupported or "能在本板运行")

m = bpurt.Model.open("model.hbm")
g = bpurt.Graph(m)                                    # 第一张图；别的图用 Graph(m, "名字")
x = np.random.rand(*g.inputs[0].dims).astype(np.float32)
y = g(x)[0]                                           # 拷入、运行、拷出
print(g.last_run)                                     # {'total_ms': ..., 'bpu_ms': ..., ...}

np.copyto(g.input(0), x)                              # 也可以：原地写输入视图，
g.run()                                               # 运行（clean 输入、invalidate 输出），
print(g.output(0).max())                              # 再原地读输出视图
```

## 模块属性

| 名字 | 是什么 |
|---|---|
| `bpurt.__version__` | 加载的库的版本，`"major.minor.patch"`（`bpurt::version()`） |
| `bpurt.ANY_CORE` | 用于 `Graph(core=bpurt.ANY_CORE)`：每次运行去最闲的核（`bpurt::kAnyCore`） |
| `bpurt.Error` | 运行时抛出的异常（`bpurt::Error`） |

## Model

一个 `.hbm` 文件：解析好，拷进 BPU 内存一次并做完重定位。它的各张图共用权重，默认也共用一个
`Scratch`。

```python
m = bpurt.Model.open(path, one_block_max=1 << 30)
```

- **`Model.open(path, one_block_max=1 << 30)`** —— 加载一个文件。每个进程只加载一次：打开一个已经
  打开的路径（按真实路径比较）得到同一个 `Model`，这时忽略 `one_block_max`。文件需要的 BPU 内存不超过
  `one_block_max` 字节时作为一块加载，更大的分两块（常量和其余部分）；`0` 表示总是一块。常量无论如何
  是一块，所以只有在有这么大的空闲块时模型才能加载。文件读不了或加载失败时抛 `bpurt.Error`。有些图
  不能在本板运行的文件照样能打开，拒绝它们的是 `Graph(...)`。
- **`Model.describe(path) -> list[GraphInfo]`** —— 不把文件加载进 BPU 内存，列出它的每张图，包括能否
  在本板运行（`GraphInfo.unsupported`）。
- **`Model.file_description(path) -> str`** —— 文件自己的描述，即厂商运行时 `hbDNNGetHBMDesc` 返回的
  内容：厂商 LLM 工具链嵌在语言模型里的配置（JSON，可达数 MB）；没有描述的文件（所有 `hb_compile`
  模型）返回 `""`。不加载文件就能读。

| 成员 | 类型 | 含义 |
|---|---|---|
| `description` | `str` | 同上，针对这个模型 |
| `path` | `str` | 文件的真实路径 |
| `march` | `str` | 编译目标的 BPU 架构：`"nash-m"`、`"nash-e"`、`"nash-p"` |
| `toolkit` | `str` | 生成这个文件的编译器版本 |
| `graph_names` | `list[str]` | 它的图，按文件里的顺序 |
| `info(graph) -> GraphInfo` | 方法 | 一张图的描述；文件里没有这个名字时抛 `bpurt.Error` |
| `scratch` | `Scratch` | 它的图默认共用的 scratch |
| `image_bytes` | `int` | 存放这个文件的 BPU 内存 |
| `image_blocks` | `list[int]` | 这些内存分成的块，字节数 |

## GraphInfo

一张图是什么、能不能在这里跑（来自 `Model.describe`、`Model.info`、`Graph.info`）。只读。

| 字段 | 类型 | 含义 |
|---|---|---|
| `name` | `str` | 图的名字 |
| `inputs`、`outputs` | `list[TensorInfo]` | 它的张量，按顺序 |
| `bpu_nodes`、`cpu_nodes` | `int` | 在 BPU 上、在 CPU 上运行的节点数 |
| `bpu_tasks` | `int` | libbpu 任务数（编给多个核的节点每个核一个） |
| `cores` | `int` | 图编译时面向的 BPU 核数 |
| `temporary_bytes` | `int` | 节点私有的临时内存（节点之间共用） |
| `intermediate_bytes` | `int` | 在 BPU 节点和 CPU 节点之间传递的张量 |
| `cpu_ops` | `list[str]` | 用到的 CPU 算子（去重），如 `"native::MatMul"` |
| `unsupported` | `list[str]` | bpurt 不能在这里运行它的原因；为空表示能 |
| `description` | `str` | 工具链为这张图嵌入的 JSON，常为空 |

## TensorInfo

一个输入或输出。只读。

| 字段 | 类型 | 含义 |
|---|---|---|
| `name` | `str` | 张量的名字 |
| `dtype` | `str` | 元素类型，用 bpurt 的名字（`"f32"`、`"s16"`……见[约定](#约定)） |
| `dims` | `list[int]` | 形状 |
| `strides` | `list[int]` | 每一维相邻两个下标之间的字节数；`-1` 表示由调用方在运行时给（见[图像输入](#图像输入运行时给行距)） |
| `byte_size` | `int` | 类型给出的张量大小：从第一个元素到最后一个元素末尾，向上取整（见过的文件里取到 256 字节），但不超出它的内存空间 |
| `buffer_size` | `int` | 绑定到这个张量的缓冲至少要有的字节数（运行时给行距的，按允许的最紧行距算） |
| `offset` | `int` | 张量在这个缓冲里的起点 |
| `alignment` | `int` | 绑定的内存必须从哪个边界开始；运行时给的行距也必须是它的倍数 |
| `scales`、`zero_points`、`quant_axis` | `list[float]`、`list[int]`、`int` | 存储值的量化：`real = scale * (stored - zero_point)`。所有 `hb_compile` 模型都为空；厂商 LLM 工具链在它的 s16 输入、缓存和 logits 上每个张量一个 scale（零点为 0）。多个 scale 时沿 `quant_axis` 每个下标一个（只有一个 scale 时为 `-1`） |

量化方式 bpurt 解不出来的张量会被拒绝，而不是给出错误的描述。

## Graph

模型里的一张图，可以运行。任务描述符在构造时建好；libbpu 任务在 `prepare()` 或第一次运行时配置。

```python
g = bpurt.Graph(model, name=None, scratch=None, cpu_threads=0, priority=0,
                timeout_ms=60000, core=0, matmul="stock")
```

| 参数 | 含义 |
|---|---|
| `model` | 那个 `Model` |
| `name` | 哪张图；`None`：文件里的第一张 |
| `scratch` | 存放中间数据和临时数据的 `Scratch`；`None`：用模型自己的。共用一个 Scratch 的图轮流跑 |
| `cpu_threads` | CPU 节点的线程数，含调用线程（最多 16）。`0`：设了 `BPURT_CPU_THREADS` 就用它，否则按 CPU 核数（不到 3 核用 1，不到 12 核用 2，否则 4） |
| `priority` | libbpu 任务优先级（见[优先级](#优先级)） |
| `timeout_ms` | 每个 BPU 段的超时；超过就算这次运行失败 |
| `core` | 多核板子上（S600 是 0..3）编给单核的图在哪个核上跑；`bpurt.ANY_CORE`：每次运行挑最闲的核。别的板子上为 `0`。编给多个核的图总是占用 0..n-1 号核 |
| `matmul` | f32 `native::MatMul` CPU 节点：`"stock"` 与厂商运行时逐位相同；`"fused"` 用乘加融合 —— 更快，精度不差，但不逐位相同，与 BLLM 给厂商运行时的 CPU 插件算法相同 |

图不能在这里运行时抛 `bpurt.Error`（消息里列出 `info.unsupported`），指定了板上没有的核也抛；
`matmul` 是别的值时抛 `ValueError`。

### 张量与视图

| 成员 | 含义 |
|---|---|
| `info` | `GraphInfo` |
| `inputs`、`outputs` | 即 `info.inputs`、`info.outputs` |
| `input_index(name)`、`output_index(name)` | 张量的下标，没有时为 `-1` |
| `input(i)`、`output(i)` | 第 `i` 个张量在所绑缓冲里的 numpy 视图，按它的行距排布（输入按 `set_input_strides` 最后设的） |
| `input_buffer(i)`、`output_buffer(i)` | 绑在第 `i` 个张量上的 `Buffer` |

张量还没绑缓冲时，图在第一次调用这些方法或第一次运行时自己分配一个。下标越界抛 `bpurt.Error`。

### 绑定内存

```python
g.bind_input(i, buffer, offset=0)     # 一个 Buffer，从 offset 起
g.bind_input(i, array)                # 或一个在 BPU 内存里的 numpy 数组
g.bind_output(i, buffer, offset=0)
g.bind_output(i, array)
```

`Buffer` 从 `offset` 起至少要有张量的 `buffer_size` 个字节，而且内存要从张量的 `alignment` 边界开始；
否则抛 `bpurt.Error`。绑定在下一次运行时生效，那次运行只改受影响的任务描述符。输出不能与这张图的
任何其他绑定重叠（在那次运行时检查）；输入之间可以共用内存。同一个 `Buffer` 可以绑到一张图的输出和
另一张图的输入 —— LLM 的 decode 和 prefill 就是这样交换缓存的。

**数组** 必须在 BPU 内存里（`bpurt.empty`、`bpurt.empty_for`、它们的视图，或图自己的视图），并与张量
相符：元素类型、形状（不计开头大小为 1 的维）、以及张量固定了的每一维行距。对运行时才给行距的图像
输入，行距从数组里取。不符时抛 `ValueError`。

### 运行

- **`run(clean_inputs=True, invalidate_outputs=True, invalidate=None, timeout_ms=0)`** —— 运行一次，
  完成后返回。`clean_inputs` 先把每个输入（整个绑定范围）的 CPU 缓存写回；生产者已经写回过、或者输入
  是 BPU 写的，就关掉它。`invalidate_outputs` 在运行之后丢掉输出的 CPU 缓存行；`invalidate` 把它限制
  在一组输出下标上（CPU 从不读的输出 —— 从一张图传给下一张的缓存 —— 不需要 invalidate）。
  `timeout_ms` 限定这次运行每个 BPU 段的时间；`0` 用图自己的。
- **`submit(clean_inputs=True, invalidate_outputs=True, invalidate=None)`** 和 **`wait()`** —— 启动一次
  运行、再把它做完。`submit()` 把图的第一个 BPU 段排进队列就返回；`wait()` 做剩下的 —— CPU 节点和后续
  BPU 段 —— 然后 invalidate 输出。只有一个 BPU 段的图（大多数视觉模型）在调用方做别的事时就整个跑完了。
  `wait()` 返回之前，图的缓冲归 BPU，同一个 Scratch 上的其他图要等。`wait()` 可以在与 `submit()` 不同
  的线程里调用，但不能与这张图上的任何其他调用同时进行。`run()` 就是 `submit()` 加 `wait()`。
- **`pending`** —— 已经 submit、还没 wait。
- **`prepare()`** —— 现在就配置 libbpu 任务，而不是在第一次运行时。
- **`g(*inputs, copy=True)`** —— 把数组拷进去（按输入顺序，形状不同时 reshape 成输入的形状；按
  `same_kind` 规则转换类型），`run()`，以列表返回输出：默认是拷贝；`copy=False` 时是输出视图，下一次
  运行会覆盖它们。输入个数不对时抛 `ValueError`。
- **`last_run`** —— 上一次运行的统计，一个 dict：

  | 键 | 含义 |
  |---|---|
  | `total_ms`、`bpu_ms`、`cpu_ms` | 这次运行、其中 BPU 段、其中 CPU 节点的耗时 |
  | `bpu_segments`、`cpu_regions` | 经过了几个 BPU 段、几段 CPU 节点 |
  | `core` | 单核 BPU 节点在哪个核上跑 |

错误：运行在 BPU 上失败时抛 `bpurt.Error`；连续两次 `submit()` 而中间没有 `wait()`、没有 `submit()`
就 `wait()`、数据要求 CPU 核做厂商的核会越界读写的事（索引越界）时也抛。

### 运行失败之后

一次运行在 BPU 上失败 —— 超时、BPU 没完成某个任务 —— 会取消它的任务，并让图变成 **`broken`**
（`True`）：拒绝再跑。**`reset()`** 释放被取消的任务，下一次运行用同样的描述符建新任务。缓冲和绑定
都保留；输出里是失败的那次留下的内容。不能在有运行进行中时调用。

```python
try:
    g.run(timeout_ms=50)
except bpurt.Error:
    if g.broken:
        g.reset()          # 不用重建图
```

## Buffer

BPU 内存，已为设备映射好；创建时清零、缓存是干净的。

| 成员 | 含义 |
|---|---|
| `Buffer.create(size)` | 通过 libbpu 分配 `size` 字节 |
| `size` | 字节数 |
| `address` | 第一个字节的 CPU 地址 |
| `device_address` | BPU 看到的地址，用于诊断 |
| `Buffer.containing(address)` | 本进程里包含这个 CPU 地址的那个活着的 Buffer 及偏移 `(buffer, offset)`，没有时为 `None` |
| `clean(offset=0, length=全部)` | 把 CPU 缓存写回（CPU 写完、BPU 读之前） |
| `invalidate(offset=0, length=全部)` | 丢掉 CPU 缓存行（BPU 写完、CPU 读之前） |
| `numpy(dtype="u8", shape=None, offset=0)` | 从第 `offset` 字节起的 C 顺序 numpy 视图：`dtype` 用 bpurt 的名字，`shape` 是列表（默认：能放下多少元素就多少）。视图让缓冲保持存活。类型不认识或放不下时抛 `bpurt.Error` |

```python
b = bpurt.Buffer.create(4096)
v = b.numpy("f32", [1024])
del b                      # v 让这块内存继续存活
v[:] = 1.5
```

## Scratch

给不会同时运行的图存放中间数据和临时数据的内存。一个模型的图默认共用一个；把同一个 Scratch 交给
不同模型的图，就能跨模型共用。它会长到挂在它上面的最大那张图的大小；用同一个 Scratch 的图轮流跑。
要让几张图同时跑（在多个线程或流里），就各给一个 Scratch。

| 成员 | 含义 |
|---|---|
| `Scratch.create()` | 一个新的、空的 Scratch |
| `size` | 目前分配的字节数（第一次运行前为 0） |

## BPU 内存里的数组

BPU 内存是 CPU 映射着的普通内存：numpy 数组可以放在里面，由 numpy 或 OpenCV 原地写，再不拷贝地绑给图。

| 函数 | 含义 |
|---|---|
| `bpurt.empty(shape, dtype=np.uint8)` | 在一块新的 BPU 内存里建 C 顺序数组（清零） |
| `bpurt.empty_for(tensor)` | 建一个与某个 `TensorInfo` 布局完全相同的数组（它的行距，含行填充），`bind_input` / `bind_output` 原样接受。对运行时给行距的张量抛 `ValueError` —— 那种用 `empty()` 建了再绑，行距从数组里取 |
| `bpurt.buffer_of(a)` | 数组 `a` 所在的 BPU 内存 `(Buffer, offset)`（它最低的字节在 `offset`）；数组在普通内存里、超出所在缓冲、或行距为负时抛 `ValueError` |
| `bpurt.clean(a)` | 把 `a` 上的 CPU 缓存写回（CPU 写完之后） |
| `bpurt.invalidate(a)` | 丢掉 `a` 上的 CPU 缓存行（BPU 写完之后） |

```python
import cv2

a = bpurt.empty((480, 640, 3), np.uint8)
cv2.resize(frame, (640, 480), dst=a)        # OpenCV 原地写 BPU 内存
roi = a[20:70, 10:110]                      # 视图共用内存；buffer_of 能找回它
b, off = bpurt.buffer_of(roi)

x = bpurt.empty_for(g.inputs[0])            # 按输入的布局
x[...] = data
g.bind_input(0, x)
g.run()                                     # 先 clean 输入
```

## 图像输入（运行时给行距）

编给 NV12 的图把亮度平面 `[1, H, W, 1]` 和色度平面 `[1, H/2, W/2, 2]`（`u8`）作为两个输入，它们的行距
和 batch 行距留给调用方（`TensorInfo.strides` 里是 `-1`），这样解码器或相机把帧放在哪儿就能直接在哪儿用。

- **`set_input_strides(i, strides)`** —— 给出全部行距，从最外层开始，例如 `[pitch * H, pitch, 1, 1]` 和
  `[uv_pitch * H // 2, uv_pitch, 2, 1]`。给出的每个行距都是 `TensorInfo.alignment` 的倍数（S100 /
  S100P 的文件是 32 字节，S600 的是 64）；行距至少是一行的字节数，至多 4 MiB；batch 行距至少是行数 ×
  行距。绑定的内存要有 batch 行距 × batch 个字节。下一次运行时生效，那次运行会检查绑定的缓冲够不够大。
  违反规则的行距抛 `bpurt.Error`；行距固定的输入只接受它本来的行距。
- **`input_strides(i)`** —— 第 `i` 个输入运行时用的行距。没设过时，图像输入用最紧的行距（一行的字节数
  向上取整到对齐）。

填充部分从来不读：像素相同，输出就与行距无关。

```python
n, h, w, c = g.inputs[0].dims                       # 亮度平面，比如 [1, 640, 640, 1]
pitch = 704                                         # >= w * c，且是 g.inputs[0].alignment 的倍数
g.set_input_strides(0, [pitch * h, pitch, c, 1])
g.bind_input(0, bpurt.Buffer.create(pitch * h))
np.copyto(g.input(0), y_plane)                      # 视图带着填充过的行

frame = bpurt.empty((h, w + 64, 1), np.uint8)       # 或者：平面是更宽的帧的一个视图
g.bind_input(0, frame[:, :w, :])                    # （每行 704 字节）；行距从数组里取
```

## 流和事件

给 BPU 和 CPU 排队的异步工作，按顺序执行，类似 CUDA stream。一个流是一个队列：调用方往里放，流自己的
线程按顺序取出来做；每个调用都立即返回。

```python
s = bpurt.Stream(priority=-1, name="")
```

| 成员 | 含义 |
|---|---|
| `launch(graph, inputs=None, outputs=None, strides=None, clean_inputs=False, invalidate_outputs=True, invalidate=None)` | 在前面排队的工作之后运行 `graph`。`inputs` / `outputs` 先绑定缓冲：`{下标: Buffer}` 或 `{下标: (Buffer, offset)}`，也可以是 `(下标, Buffer[, offset])` 的序列。`strides`：图像输入的 `{下标: [行距]}`。其余参数同 `Graph.run` |
| `host(fn)` | 在前面排队的工作之后，在流的线程里持有 GIL 调用 `fn()`。抛出的异常让流失败（变成带原消息的 `bpurt.Error`）。它可以往流里排更多工作，但不能等这个流本身 |
| `record(event)` | 前面排队的工作做完时，`event` 完成 |
| `wait(event)` | 让之后排队的工作等到 `event`（按最后一次 record，可以在任何流上）完成；从没 record 过的事件不用等 |
| `synchronize()` | 阻塞到排队的工作全部做完；抛出上次调用以来的第一个失败 |
| `query()` | 排队的工作都做完了吗？ |
| `name` | 给的名字 |
| `close()` | 做完排队的工作（没人取走的失败就丢掉），放开持有的图；这个对象之后仍然可用，但变成默认选项的流 |

`priority`（≥ 0）是在这个流上启动的每张图运行时用的 libbpu 优先级；`-1` 保持每张图自己的。流会一直
持有在它上面启动过的图，直到 `synchronize()` 或 `close()`。

```python
e = bpurt.Event()
```

| 成员 | 含义 |
|---|---|
| `query()` | 流走到这个事件最后一次 `record()` 的位置了吗？从没 record 过的事件算已完成 |
| `synchronize()` | 阻塞到走到为止；它之前的工作失败了就抛 `bpurt.Error` |
| `failed` | 它之前的工作失败了吗？（完成之前一直是 `False`） |
| `Event.elapsed_ms(start, end)` | 两个已完成事件之间的毫秒数，按各自被走到时的主机时钟；任何一个没 record 或还没走到时抛 `bpurt.Error` |

规则：

- 在流上启动的图，在这次启动完成之前归这个流：在那之前不要调用它的任何方法，也不要把它启动到别的流上
  （等一个在启动之后 record 的事件，或者 synchronize 这个流）。
- 共用一个 Scratch 的图（默认同一个模型的图）即使在不同流上也轮流跑；要让它们同时跑就各给一个 Scratch。
  用到 S600 片上 L2 内存的图（用 `max_l2m_size` 编译的文件）不管用哪个 Scratch，彼此都轮流跑：一个进程只有一份 L2M。
- 先写输入，再 clean 它（或传 `clean_inputs=True`），然后读它的那次启动才运行。
- 失败会粘住：一次启动或一个 host 函数失败后，流跳过之后的启动和 host 函数，把它 record 的事件标为失败，
  `synchronize()` 抛出第一个失败 —— 之后流恢复可用。等待一个失败事件的流也会失败。

```python
s = bpurt.Stream(name="cam")
done = bpurt.Event()
for k, frame in enumerate(frames):              # 每一帧有自己的输入、输出 Buffer
    s.launch(g, inputs={0: frame.inp}, outputs={0: frame.out}, clean_inputs=True)
    s.host(lambda k=k: results.append(k))
s.record(done)
s.synchronize()                                 # 有失败就抛出
```

## 多核（S600）

编给多个核的图自动占用 0..n-1 号核。编给单核的图在 `core` 指定的核上跑。要用满 4 个核，就每个核建一张
图，各配一个 `Scratch`，在不同线程或流里跑；或者每张图都给 `core=bpurt.ANY_CORE`，每次运行就去本进程
在途运行最少的那个核（并列时轮流）。`last_run["core"]` 记下这次去了哪个核。只有一个核的板子上，
`ANY_CORE` 就是 0 号核。

```python
m = bpurt.Model.open("yolo11n.hbm")
graphs = [bpurt.Graph(m, core=bpurt.ANY_CORE, scratch=bpurt.Scratch.create()) for _ in range(8)]
# 每张图在自己的线程或流里跑，它们会自己分摊到各个核上
```

## 设备、内存与负载

这些只读文件 —— /proc、sysfs、设备树：不分配内存，不提交任务。

- **`bpurt.device() -> dict`** —— `board`（设备树里的型号名）、`cores`（BPU 核数）和 `marches`（bpurt
  在这里能跑的代码：单核板子是 `["nash-m", "nash-e"]`，四核的是 `["nash-p"]`）。
- **`bpurt.bpu_memory() -> dict`** —— BPU 内存：设备树预留的 ION 区，以及各进程占了多少，由每个进程
  持有的 dma-buf 汇总而来（`/proc/<pid>/fdinfo`、`/proc/<pid>/maps`）。耗时几毫秒。

  | 键 | 含义 |
  |---|---|
  | `regions` | `[{"name", "size"}]`，每个 ION 区，按设备树顺序 |
  | `capacity` | BPU 内存来自的那些区（不含片上 SRAM） |
  | `largest_region` | 带缓存的内存来自的最大的区；一次分配不能跨区的板子（S600）上，比它大的图根本加载不了 |
  | `spans_regions` | 一次分配可以由几个区拼成（S100 / S100P） |
  | `used`、`free` | 列出的进程持有的量，每个缓冲只算一次；`capacity - used`（是上限） |
  | `users` | `[{"pid", "name", "user", "bytes", "buffers", "uses_bpu"}]`，从大到小；`uses_bpu`：打开了 BPU 设备 |
  | `complete` | 每个进程都查到了（以 root 运行时为真） |

  看不到的：内核驱动自己持有的缓冲（相机和编解码流水线），以及 —— 不是 root 时 —— 别的用户的进程。
  所以 `free` 是上限。
- **`bpurt.bpu_memory_of(pid) -> int`** —— 一个进程持有的 ION 字节数（共享的缓冲按全额算）。对进程
  自己是精确的：一个模型占了多少，就是加载前后之差。
- **`bpurt.bpu_status() -> dict`** —— `board`、`load`（所有核，百分比）、`temp_c`（BPU 的温度传感器，
  没有时为 `None`）和 `cores`：`[{"index", "load", "queue_free", "power", "freq", "governor"}]` ——
  驱动按大约最近一秒平均的负载百分比、核的硬件队列里的空位、`"active"` 或 `"suspended"`、调频器最近
  设定的频率（Hz）、devfreq 调频器名。板子没给的为 `-1`、`0` 或 `""`。
- **`bpurt.allocated_bytes() -> int`** —— 本进程通过 bpurt 持有的 BPU 内存（模型、缓冲、scratch、
  描述符）。

不要用"一直分配到失败"的办法探测剩余内存：那会让别的进程同时分配失败，而 ION 在跨区分配失败时的出错
路径可能让内核崩溃。`bputop` 以交互方式显示同样的数字。

## 时间线

Chrome trace 事件格式的时间线，用 Perfetto（ui.perfetto.dev）或 chrome://tracing 打开：每次图运行、
每个 BPU 节点（按核分轨）、每段 CPU 节点（按算子名标注）、流的 host 函数和等待。

| 函数 | 含义 |
|---|---|
| `bpurt.trace_start(path)` | 开始记录（正在进行的记录先写出） |
| `bpurt.trace_stop()` | 写出文件并停止；没在记录时什么也不做；文件写不了时抛 `bpurt.Error` |
| `bpurt.tracing()` | 现在在记录吗？ |

`BPURT_TRACE=file.json` 记录整个进程，退出时写出。BPU 的时间是主机看到的时间，包括在核上排在别的工作
后面的那段。

## 优先级

- **`Graph.priority`**（可读可写；也可以 `Graph(priority=...)`）—— libbpu 任务优先级，从下一次运行起
  生效：0 最低，值大的先从队列里取。驱动有 8 级，硬件有 3 级，所以在 BPU 内部大于 2 的值不会超过 2。
  编给多个核的节点，只要属于用不同 `Scratch` 的图、优先级相同，就可以同时在 BPU 上；优先级不同的那个
  要等本进程没有这样的节点在跑，并且永远不会超过它们。
- **`bpurt.priority_from_ucp(ucp_priority) -> int`** —— hobot UCP 优先级（0..255）对应的 libbpu 优先级，
  与 libdnn 的映射相同：255 → 2，254 → 1，更低的 → 0。

## 矩阵乘（bpurt.ops）

`bpurt.ops` 在 BPU 的张量引擎上做 int8 矩阵乘，结果的每个元素都是精确的 int32 和。BPU 这一半是离线编好、随包
安装的一包 tile 图（板上没有编译器）；任意尺寸都靠切块完成，BPU 赢不了的尺寸在 CPU 上算（int8 点积，用满所有
核）。只用于 RDK S100 / S100P：S600 的张量引擎保不住 int32 和的精确，在那里每次调用都在 CPU 上跑。

```python
import numpy as np, bpurt
a = np.random.randint(-128, 128, (2048, 2048), np.int8)
b = np.random.randint(-128, 128, (2048, 2048), np.int8)
c = bpurt.ops.gemm_s8(a, b)                  # int32；等于 a.astype(np.int64) @ b
bpurt.ops.last()                             # {'device': 'bpu', 'tile': 'gemm_s8s32_1024x2048x1024', ...}
```

- **`bpurt.ops.gemm_s8(a, b, out=None, device="auto", threads=0) -> np.ndarray`** —— int8 的 `M × K` 矩阵
  `a` 乘 `K × N` 矩阵 `b`，得到 int32 的 `M × N` 数组。K 不超过 131071 时精确；超过时两种设备都按 2^32
  取模回绕。`device`：`"auto"`（按估计选更快的）、`"bpu"`（没有核包时抛 `bpurt.Error`）或 `"cpu"`。
  `out`：写入用的 int32 `M × N` 数组。`threads`：CPU 线程数，0 表示取 `BPURT_CPU_THREADS`，否则用所有核
  （最多 16 个）。普通内存和 BPU 内存里的数组都行；行必须连续（其他布局先拷贝）。调用期间释放 GIL；多个
  线程同时调用时轮流用 BPU。
- **`bpurt.ops.last() -> dict`** —— 本线程上一次调用做了什么：`device`、`tile`（用的 tile 图）、`launches`、
  `estimate_ms`、`total_ms`、`bpu_ms`，以及其余时间花在哪里：`stage_ms`（把 `a`、`b` 拷进 BPU 内存）、
  `store_ms`（把 tile 拷进结果）、`wait_ms`。
- **`bpurt.ops.estimate(m, k, n, threads=0) -> dict`** —— `"auto"` 据以选择的估计，不实际运行：`bpu_ms`
  （没有核包时为 `inf`）、`cpu_ms`、`tile`、`launches`。
- **`bpurt.ops.kernels() -> dict`** —— 核包：`found`、`path`、`march`、`bytes`、`tiles`（`graph`、`m`、`k`、
  `n`、`ms`——打包时测得的单次耗时），找不到时还有 `why_not`。依次在 `$BPURT_OPS_DIR`、
  `<libdir>/../share/bpurt/ops` 里找。
- **`bpurt.ops.release_buffers()`** —— 释放调用之间保留的 BPU 内存。

RDK S100P 上（中位数，6 个 CPU 线程，随机 int8，同一块板上与 numpy 对比）：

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

与同一块板上的 numpy 对比（Python，中位数；numpy 的 float32 矩阵乘走它的 BLAS，只有每个和都小于 2^24
时才精确；int32 矩阵乘没有 BLAS）：

| M × K × N | numpy int32 `@` | numpy float32 `@` | `bpurt.ops`，CPU | `bpurt.ops`，BPU |
|---|---|---|---|---|
| 512³ | 331 ms | 1.74 ms | 0.49 ms | **0.36 ms** |
| 1024³ | 4956 ms | 12.6 ms | 3.35 ms | **0.76 ms** |
| 2048³ | — | 96.6 ms | 25.0 ms | **2.34 ms** |
| 4096³ | — | 765 ms | 201 ms | **17.1 ms** |

## 环境变量

| 变量 | 作用 |
|---|---|
| `BPURT_TRACE=file.json` | 记录整个进程的时间线，退出时写出 |
| `BPURT_TRACE_MAX=n` | 时间线最多记多少个事件（默认 2,000,000，超出时在文件里注明） |
| `BPURT_CPU_THREADS=n` | `cpu_threads` 为 0 时 CPU 节点的线程数（最多 16）；`threads` 为 0 时也用于 `bpurt.ops` |
| `BPURT_OPS_DIR=dir` | `bpurt.ops` 先在这里找核包，再找 `<libdir>/../share/bpurt/ops` |
| `BPURT_REFUSE=a.hbm:b.hbm` | 把列出的文件（按真实路径）当作不能运行，原因写 "listed in BPURT_REFUSE"，用来测试程序在 bpurt 不能跑某个文件时的退路 |
| `BPURT_TASK_RING=1` | 每张图只占每个核一个 BPU 任务，而不是每个节点每个核一个：全板 1022 个任务 ID 占得少，每个节点每个核多约 9 µs。不设时，任务 ID 不够的图会自己改用这种方式 |

## Python 包没有的东西

C++ 库里有、Python 包里没有的：

- `Buffer::wrap()`（使用厂商 hb_mem 分配器的内存）和 `ExternalMemory`；
- `shutdown()` —— 进程退出时自动执行；
- `submit()` 和 `Stream.launch()` 上的单次超时（`run(timeout_ms=...)` 有）；
- `bpu_status()` 里每个核的 `min_freq` / `max_freq`（`bputop --json` 会打印）；
- `bpurt/opencv.h` 和 `bpurt/dnn_compat.h`，它们是 C++ 头文件；在 Python 里，OpenCV 可以原地写
  `bpurt.empty()` 建的数组（`dst=`）。
