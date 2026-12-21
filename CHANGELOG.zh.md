# 更新日志

[English](CHANGELOG.md) | **简体中文**

bpurt 的所有重要变更都记录在这里。格式遵循
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/)，版本号遵循
[语义化版本](https://semver.org/spec/v2.0.0.html)。主版本号为 0 期间，次版本号的变化可能改变 ABI：
库的 soname 带主、次版本号（`libbpurt.so.0.3`）。

<!-- 本文件原样发布：写的时候就要达到可公开发布的标准。不得出现本地文件系统路径、机器名、客户信息，
     也不得链接不随它一起发布的文档。中文版与英文版（CHANGELOG.md）逐版本、逐条目对应。 -->

## [Unreleased]

## [0.3.1] — 2026-12-20

ABI 没有变（`libbpurt.so.0.3`）：对着 0.3.0 编译的程序（包括 BLLM 0.13.0 和 bcdl 0.12.1）不用重新编译
就能用这个版本。

### 新增
- **S600 的片上 L2 内存（L2M）：用 `max_l2m_size` 编译的图可以跑了。** S600 的 BPU 有 24 MiB 这种内存，
  这类图把一部分临时数据放在那里；四核编译的图每个核一块，每个核的任务都要访问全部四块。以前这类图被拒绝
  （"memory space region_6000 is not in DDR"），BLLM 只能用 libdnn 跑，而 libdnn 要在启动前设好
  `HB_DNN_USER_DEFINED_L2M_SIZES`。现在 bpurt 像厂商运行时一样取 L2M：从 hb_mem 的 SRAM 堆按核各取一块
  6 MiB 的分区，给每个核都映射上，按厂商的规则排布（按节点列出的顺序，放进第一个放得下的分区，按文件要求
  对齐，每个节点都从头排）。什么都不用设。
  - 一个进程只有一份 L2M，有图第一次需要时取，用它的最后一张图释放时归还。用到它的图不管用哪个 Scratch，
    彼此都轮流跑。
  - L2M 属于整块板：一个进程占着的部分，别的进程拿不到。拿不到时，建 Graph 抛出 `bpurt::Error`。厂商运行时
    拿到的那份一直占到它的进程结束。
  - 在 S600（系统软件 5.1.0）上，用单核、双核、四核编译的样本核对过：厂商运行时为它们生成的 17 个任务
    描述符逐字节相同；输出逐位相同，两个线程同时跑也一样；失败路径；连续 300 次运行。
  - PaddleOCR-VL-1.8 的四核版经 BLLM：145 个版面元素的回复与 libdnn 逐字相同，decode 162–170 →
    189–199 tok/s，视觉塔每张图 98–114 → 94–110 ms。

### 变更
- `bpurt_compare` 遇到带 L2M 临时数据的文件时，把 libdnn 放到子进程里跑，因为 libdnn 要占着 L2M 直到进程
  结束。没设 `HB_DNN_USER_DEFINED_L2M_SIZES` 时，它设成 `6:6:6:6`。`--fail` 也会让 L2M 分配失败。

## [0.3.0] — 2026-12-19

库的 soname 改为 `libbpurt.so.0.3`：对着 0.2 编译的程序要重新编译。0.2 的接口没有删改，重新编译即可；
BLLM 0.13.0 和 bcdl 0.12.1 就是对着这一版编译的。

### 新增
- **`bpurt::ops`：在 BPU 的张量引擎上做 int8 矩阵乘，结果的每个元素都是精确的 int32 和**（`include/bpurt/ops.h`；
  Python 里是 `bpurt.ops.gemm_s8(a, b)`）。`gemmS8S32(M, N, K, A, lda, B, ldb, C, ldc)` 接受任意尺寸、任意对齐、
  普通内存或 BPU 内存。板上没有编译器，所以 BPU 这一半是离线编好的 32 个 tile 图（`ops/gemm_nashm.hbm`，
  1.0 MB，装在 `<prefix>/share/bpurt/ops`；`tools/ops/gen_gemm.py` 能逐字节地重新生成）：边长 2048、1024、512
  的方块，矮宽型和高窄型的 tile，每种都有一串 K，最大 8192。一次调用用一种 tile 形状：A、B 按块拷进 BPU 内存
  （补零），这时前一个 tile 正在跑；同时有两个 tile 在跑，CPU 把算完的 tile 拷进 C，并把 K 超过最大 tile 的部分
  加起来。BPU 赢不了的尺寸在新写的 CPU 核上算（int8 点积，用满所有核）。`Device::Auto` 按各 tile 实测的耗时
  估计，选更快的那个；`lastGemm()` 说明一次调用做了什么、时间花在哪里。
  - 两种设备都精确：`bpurt_ops_test check` 把每个元素与 int64 参照比较——随机值、±128 极值、不在 tile 网格上的
    尺寸、未对齐的行、K 切成最多 18 段、K = 131071（和不会溢出的最大值）及更大（两种设备回绕得一样）。
  - RDK S100P，整个调用的中位数，对比用满 6 个核的新 CPU 核（每一行 `Auto` 都选中了更快的设备；分界在 448³ 左右）：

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

    同一块板上的 numpy：2048³ 用 float32（走它的 BLAS，只有小于 2^24 时精确）96.6 ms，1024³ 用 int32 4956 ms；
    `bpurt.ops.gemm_s8` 分别是 2.34 ms 和 0.76 ms。
  - S600 上不用 BPU。它的张量引擎在和超过 2^16 后只保留约 16 位有效数字（s32、f32 输出实测都一样；输入全为
    常数时仍然精确），给不出精确的 int32 和；在 S600 上 `gemmS8S32` 在 CPU 核上跑（16 线程下 2048³ 用 9.1 ms）。
  - 没有做的，以及原因：
    - 卷积：BPU 快的是为这一层编译的图，hb_compile 本来就能生成。经 im2col 后，一个 128 × 128 × 64 的 3×3 层
      变成 16384 × 576 × 64 的乘法：BPU 2.1 ms、CPU 2.6 ms，还没算 im2col 本身；
    - 逐元素运算、转置、归约：BPU 读写内存不比 4 个 CPU 核快，每次运行还要付约 0.15 ms；
    - s8 或 f32 输出：scale 编在图里；需要时由精确的 s32 转换。
- **需要的 BPU 任务 ID 比板子剩下的多的图也能跑了。** 每个 BPU 节点为它跑的每个核常驻一个 libbpu 任务，只配置
  一次。任务背后的 ID 全板只有 1022 个、所有进程共用，编给四个核、节点又多的图要占几百个（S600 上 Qwen3.5-4B
  的 prefill 占 868 个）。现在板子剩下的不够，或者这张图自己就要 1022 个以上时，图改成每个核只占一个任务，
  提交每个节点时再把它指向该节点的描述符；一张图同一时刻只有一个节点在 BPU 上。`BPURT_TASK_RING=1` 让每张图都
  这样做，把 ID 留给别的程序：libdnn 每次运行要占一张图的全部任务，ID 没了就失败。输出逐位相同；每个节点每个核
  多约 9 µs。
  - S600 上，四核编译、301 个 BPU 节点的分段探针（1,204 个任务）和 1,101 个单核节点的探针，libdnn 跑不了，
    现在分别只占 4 个和 1 个任务就能跑，每次输出相同。251 个四核节点的那个（1,004 个任务）两种方式都与
    libdnn 的输出相同，每节点每核一个任务 57.8 ms，每核一个任务 66.7 ms（中位数）。
  - 强制这种方式时，所有多核 SPU 样本、以及每个核上的所有单核样本都与模拟器输出相同；S100P 上 Qwen3.5-0.8B
    和 2B 的 prefill（199 个节点）从 169.4 → 171.2 ms、192.2 → 193.9 ms。
  - 一个任务都拿不到时，报错里会说本进程占着多少个。
- `bpurt_turn_test`（两张多核图从两个线程一起跑，优先级相同和不同），以及 `bpurt_compare --wrap-regions`
  （输入输出放在一块比 ION 区域还大的外部缓冲里；没有脚本会跑它，见 CONTRIBUTING）。在 S100P 上跑过一次：
  缓冲 5184 MiB、跨两个区域，深度模型的输出在缓冲开头、中间、末尾都逐位相同，但释放这块缓冲时驱动对 BPU 的映射打出
  "Failed to unmap previous"。这行日志在那块板子上出现过之后内核就崩溃过，所以跑完重启了板子；`ExternalMemory`
  的文档现在写明，交给 bpurt 的外部缓冲要放在一个区域之内。

### 变更
- **编给多个核的节点，优先级相同时在同一进程里可以交叠。** 以前一个进程里一次只有一个，因为两个以不同优先级
  交叠时可能互相永远等下去。优先级相同时不会：每个节点的任务送到它所有的核时，中间不夹别的节点的任务，每个核
  也按这个顺序取（S600 上同优先级约 850 次交错，没有一次卡住）。优先级不同的节点仍然一次一个，先来先跑。S600 上
  两张四核图在两个线程里循环跑（256 行的 TopK 和单个 TopK）：每张 168.6 → 180.3 次/秒；一张四核、一张双核：
  95.0 → 101.4；每次输出都对，没有超时。

### 修复
- **内存空间装得下元素、装不下类型取整部分的输出可以跑了。** 编给两个或四个核的 TopK 900 of 4096
  （f32 [1,900]，3,600 字节）拿到的输出空间是 3,712 字节，而它的类型按 256 取整写的是 3,840，bpurt 就拒绝了这个
  文件。现在只要求元素放得下，这时 `TensorInfo::byte_size` 是这块空间从张量起点开始能装的字节数。S600 上，
  四个编译结果里 libdnn 每次结果都一样的那三个，30 次全部与模拟器输出相同，与 libdnn 逐位相同，描述符与厂商
  运行时的逐字节相同；第四个（工具链 4.4.8、四核）在 libdnn 上每次输出也不一样，在 bpurt 上同样：是这个编译
  结果里的竞争。

## [0.2.1] — 2026-12-18

工具链 4.7.5 把 Sort 放在 CPU 上的文件，以及 S600 上调用 SPU 代码的节点（为一个核或多个核编译的），
现在也在 bpurt 上跑，逐位相同。ABI 不变：对着 0.2.0 编译的程序直接用这个库。

### 新增
- **`native::Sort` 的 CPU 核。** 工具链 4.7.5 起，编译器把 Sort 放在 CPU 上（4.4.8 放在 SPU 上），
  bpurt 装载这样的文件时拒绝，建在它上面的程序于是改用 libdnn 跑；现在它们在 bpurt 上跑，逐位相同。
  厂商的核把沿排序轴的每一行做成 (值, 下标) 对，下标窄化成下标输出的类型，再用 libstdc++ 的
  `std::sort`（`stable` 为真时用 `std::stable_sort`）按 `a.v < b.v || (a.v == b.v && a.i < b.i)`
  排（降序时是 `a.v > b.v`）。所以相等的值两个方向都保持下标的顺序，-0.0 与 0.0 相等，写出的值是输入
  自己的位。NaN 与任何数比较都是 false，NaN 排到哪里由两种算法的每一步决定：含 NaN 的行，bpurt 按同样
  的步骤排（introsort 的取中、分区和堆排序兜底；归并排序每 7 个一段和各次归并）；其他行只有一种排法，
  按 64 位键排（48 个元素起用基数排序）。
  - 值是 f32、f16、s8、s16、s32、s64；下标是 s8、s16、s32、s64；任意轴，行可以有跨距。
  - 都是直接调厂商的核找出来的：1 到 4097 个元素、含 NaN（从没有到全是）、平局、±0 和 inf 的 5040 行，
    它给出的都是 `std::sort` / `std::stable_sort` 按上面的比较给出的结果；其他每个候选 —— `std::pair`
    的 `operator<`、只比值、降序等于升序反转、NaN 当最大值、两种算法对调 —— 都有一千多行不同。
  - `bpurt_kernels_vs_stock` 有 785 个 Sort 用例，两个输出连同补齐字节逐字节比较：每种值类型配每种下标
    类型；平局、±0、两种符号的 quiet 和 signalling NaN、±inf、次正规数；有序、逆序、全相等的行；1 到
    70,000 个元素的行；用 McIlroy 的 adversary 构造、把 introsort 逼到堆排序的行，以及堆排序的那一段里有
    平局的；编译器交给这个节点的补齐行和轴；分到多个线程上的行；窄化后回绕的下标；以及必须拒绝的类型和属性。对核做的 18 处
    会改变结果的改动，每一处都让它失败。
  - 在 S100P 上，32 个带 CPU Sort 的工具链 4.7.5 小文件（每种值类型、两个方向、稳定与否、末轴、中间轴
    和首轴、s8 到 s64 的下标、BPU 节点补齐过的行、量化图 —— 其中的 Sort 收到的是反量化后的 f32）在三个
    输入种子下都与 libdnn 逐位相同；50 次的 soak 后每个输出和占用的内存都不变，失败路径也都通过。
    逐个核比（中位数，每次一个不同的输入，一个核），在这些文件交给它的形状上 bpurt 的核快 1.8–5.1 倍，
    5000 个元素的一行快 7.6 倍（444 → 59 µs）。整个文件，libdnn → bpurt，中位数，各在自己的进程里轮流
    测：0.055–0.057 → 0.013 ms（[1,8,64] f32）、0.072–0.077 → 0.006 ms（[2,300] s16）、0.57 → 0.061 ms
    （[1,5000] f32），Sort 前后有 BPU 节点的 0.56–0.57 → 0.37–0.42 ms。
  测试板上 204 个模型文件 —— 77 个文件的回归集、BCDL 和 BLLM 的都在内 —— 没有一个有 CPU Sort，所以别的
  都不变。
- **有多个结果的节点的某一个结果的视图。** 沿中间轴或首轴的 Sort 在 CPU 上没有别的节点相邻时（编译器在
  BPU 上做转置，让这个节点沿末轴排），它的结果经 `native::View(Tensor, Tensor)` 节点往下传：这些视图把
  两个结果都列为输入，输出落在其中一个上。这样的视图现在也当作什么都不用做，与只有一个输入、输出落在它
  上面的视图一样：厂商的 View 核（一到四个输入）都不碰内存直接返回（`bpurt_kernels_vs_stock` 检查它们
  什么都不写）。输出在别处的视图仍然拒绝。测试板上 204 个模型文件里没有一个有多输入的视图。
- **nash-p 文件里的 SPU 调用：调用 SPU 代码的节点现在在 S600 上也能跑。** 每个 BPU 核各有一份 SPU
  代码的拷贝，摆放方式与厂商运行时相同。原因是每个核的固件按这个核看到的地址链接它要运行的那一份，而
  S600 的四个核看同一块内存的地址各不相同。单核板子上仍是原来那一份。在 S600 上用五个各有一个 SPU
  调用的模型验证（两个是编译器生成的 TopK，三个在 TopK 的位置换成了我们自己的核）：
  - 为核 0、2、3 生成的描述符和 SPU 表与厂商运行时的逐字节相同；
  - 四个核上的输出都与工具链的模拟器相同，约 1400 次运行：每个进程用一个核；一个进程用全部四个核，
    包括每个核一个图、四个线程各一个 `kAnyCore` 图、在每个核上轮流装载、运行、释放；每份拷贝都只由
    它自己的核按这个核的地址链接；
  - libdnn 的输出相同。4096 取 900 的 TopK 模型：libdnn 1.41 ms，bpurt 1.17 ms（200 次的中位数，
    两者交替测，用同一个测量程序）。
- **多核编译的节点（nash-p）里的 SPU 调用。** 这种节点里每个核的 task 各有自己的调用（文件标明每个调用
  属于哪个核），厂商运行时给每个核的描述符只放这个核的调用、以及这个 task 的调用数；bpurt 现在也这样做。
  在 S600 上用 28 个这样的文件验证（七个 TopK 图：串联的、并列的、多行的，各用两个工具链版本按两核和
  四核编译）：
  - 其中 9 个文件每个核的描述符、变量表和 SPU 表（共 28 个描述符）与厂商运行时生成的逐字节相同；
  - 其中 23 个的输出与工具链的模拟器相同（各 30 次），与 libdnn 逐位相同；一个进程里四核的 SPU 图和
    每个核上的单核 SPU 图一起跑、四个线程，240 次全部相同，每个核的那份代码都由这个核自己链接；
  - 4096 取 900 的 TopK 的四个版本被拒绝，原因与 SPU 无关：它们 f32 输出的类型大小（3840 字节，带填充）
    比多核编译给它的输出内存空间（3712 字节）大。另有一个没有模拟器参照（模拟器在它上面崩溃）。

### 变更
- **SPU 调用的同步点改为从文件读取。** 调用记录的第 4、5、6 个字段是调用前、调用后 SPU 与节点指令会合的
  地方（核上的硬件缓冲计数器，等待或加一），以及发起调用的 task 所在的核。SPU 表里的记录现在由它们生成，
  不再写成常量。见过的文件都用同一对：调用前等 2 号计数器，调用后给 3 号计数器加一；用别的组合的文件一律
  拒绝。另外 20 个 nash-m 模型（十种调用形态——三个调用串联、两个互不相关的调用、TopK 和 Sort 先后
  两种顺序、调用在节点开头或末尾、两个调用之间夹着张量引擎的计算、很小和很宽的 TopK——各用两个工具链
  版本编译）的描述符和两张表与厂商运行时的逐字节相同，20 个的输出都与模拟器、libdnn 相同（4.7.5 编译的
  两个把 Sort 放在 CPU 上，走新的 Sort 核）。77 个文件的回归仍然逐位相同。

### 修复
- **核 1–3 的描述符里，SPU 代码那一项的 CPU 地址改为第 0 份拷贝的地址**，与厂商运行时相同；它的设备、
  主机地址仍是这个核自己那一份的（固件链接的是那一份）。固件不用这个 CPU 地址（以前的输出也是对的），
  但现在每个核的描述符都与厂商运行时的逐字节相同。`bpurt_desc_dump --against` 改为像图那样生成这一项，
  不再直接取抓到的值——正是后者掩盖了这个差别。

## [0.2.0] — 2026-12-17

测试用的 RDK S100P 上，厂商运行时能跑的模型文件（BCDL 的、BLLM 的和 77 个文件的回归集）现在 bpurt
都能跑，而且逐位相同；在那块板子上被拒绝的只剩 nash-p 文件，它们要 S600。

### 新增
- **LayerNorm、Linear 和分块量化 MatMul 的 CPU 核。** 厂商运行时用标量参考实现跑这些算子；bpurt 现在有
  自己的，每个都与厂商的结果逐位相同。公式是对厂商的核喂专门构造、能区分各种候选的输入（舍入的中点、
  饱和、溢出、NaN）一个个找出来的。
  - `native::LayerNorm` 和 `LayerNormNoAffine`，f32 和 f16，任意归约轴。
  - `native::Linear`，f32 和 f16。f16 下每一步都在 float 里算、再舍入成 f16，与厂商的核一样，而不是一次
    融合的 f16 运算。
  - `quant::BlockQuantize`（一行一块）和 `native::BlockQuantizedTransRhsMatmul`，后者用 int8 点积。
  - `native::Cast` 从 s64 到 s16，以及有多个输出的 CPU 节点。
  - `native::MatMul` 也接受二维操作数、把前导维折成一个 batch，以及 batch 广播。

  逐个核比，新的比厂商的快 6–16 倍。S100P 上整模型端到端，与 libdnn 逐位相同：

  | 模型 | libdnn | bpurt |
  |---|---|---|
  | 带 InstanceNorm 的 OSNet | 80.9 ms | **8.4 ms** |
  | ResNet-18 分类 | 0.93 ms | **0.85 ms** |
  | 分块量化 Linear 基准 | 13.1 s | **0.92 s** |

  `bpurt_kernels_vs_stock`（需要厂商的 CPU 核头文件，`-DBPURT_HBTL_INCLUDE_DIR`）在板上逐个核重做这个
  比较。77 个文件的回归集仍然逐位相同。
- **`GraphOptions::matmul`** 选择 f32 `native::MatMul` 节点的算法：`MatMulKernel::Stock`（默认）与厂商的核
  逐位相同；`MatMulKernel::Fused` 是用乘加融合、更快的那个，即 BLLM 给厂商运行时的 CPU 插件所用的核。
  Python：`Graph(matmul="stock" | "fused")`。
- **SPU 调用：在 BPU 的 RISC-V 核上运行代码的 BPU 节点。** 编译器把 Sort 和 TopK 放在 SPU（BPU 里的
  RISC-V 核）上，每个文件编成一个共享对象，由节点自己的指令调用。这段代码由 BPU 固件自己装载和链接；bpurt
  给它备好代码的拷贝和它需要的两张表（调用的变量表和调用表）。只接受见过的情形 —— nash-m 文件、每个节点
  一个任务、参数是静态形状的 s8、s16、f16 或 f32 —— 其余的拒绝并说明原因。与厂商运行时对照：它为 21 个
  节点生成的描述符和表（其中 17 个有 SPU 调用：来自两个工具链版本的 12 个小 TopK / Sort 模型、4 个带
  4096 选 900 TopK 的检测模型、1 个带两个 Sort 的视觉塔）bpurt 生成的逐字节相同。S100P 上与 libdnn 逐位
  相同：
  - 4 个带 SPU TopK 的检测模型：libdnn 27.2 / 47.1 / 26.3 / 63.5 ms，bpurt 27.2 / 47.0 / 26.2 / 51.0 ms；
    连续 50 次运行结果不变，内存稳定；
  - 5 个带 SPU Sort、CPU 上有 LayerNorm / Linear / Cast 的 SigLIP 变体：快 2.3–2.4 倍（29.6 → 12.3 ms，
    70.9 → 31.1 ms）；f16 Linear 在 CPU 上的快 15 倍（52.6 → 3.5 s）。

  固件会记住它链接过的代码的状态：在同一个进程里，一个模型加载、运行、释放后再加载，下一次运行时 BPU 会
  卡住。所以 SPU 代码的拷贝和它的表每个进程按内容只建一次，字节相同的模型和图共用，一直保留到进程退出。
  跨进程没有这个问题：在另一个进程一直让 BPU 忙着的情况下，24 个进程先后用 bpurt 跑 SPU 模型（另有 8 个用
  厂商运行时），每个输出都相同，每次等待都返回了。
- **`Graph::reset()` 和 `Graph::broken()`。** 一次运行在 BPU 上失败（比如超时）会取消它的任务，让图变成
  broken；以前唯一的办法是重建图。`reset()` 释放被取消的任务，下一次运行用同样的描述符分配、配置新任务。
  缓冲和绑定都保留。Python：`Graph.reset()`、`Graph.broken`。`bpurt_reset_test` 用 1 ms 超时让一次运行
  失败，检查图变成 broken 并拒绝运行，reset 后检查下一次运行与之前的输出逐位相同，如此十次：在 S100P 上
  （一个 PointPillars 骨干网络）全部成立，bpurt 持有的 BPU 内存不变。
- **BPU 内存里的 `cv::Mat` 和 numpy 数组，不拷贝地绑给图。**
  - `Buffer::containing(p)`：内存包含 CPU 地址 `p` 的那个活着的 Buffer，以及 `p` 在其中的偏移，这样以
    普通指针传来传去的内存也能绑给图。
  - `include/bpurt/opencv.h`（只有头文件；bpurt 不链接 OpenCV；OpenCV 4 和 5 都行）：Mat 都在 BPU 内存里
    的 `cv::MatAllocator`，可以设成 OpenCV 的默认分配器；`mat()`，以及按图的图像张量布局建 Mat 的
    `matFor(TensorInfo)`；对 BPU 内存里任何 Mat（包括 ROI）都能用的 `bufferOf()`；`bindInput()` /
    `bindOutput()`，运行时给的行距从 Mat 的 step 取；`clean()` / `invalidate()`。
  - Python：`bpurt.empty()`、`empty_for(tensor)`、`buffer_of()`、`clean()`、`invalidate()`；
    `Graph.bind_input` / `bind_output` 接受 BPU 内存里的 numpy 数组（运行时给的行距从数组里取）。`cv2`
    可以原地写这样的数组（`dst=`）。

  在 S100P 上，OpenCV 直接把一帧 NV12 转换进绑在 YOLO 图上的 Mat，输出与把同样的像素拷进图自己的输入
  逐位相同；Y 平面是更宽的帧里的一个 ROI 时也一样（`bpurt_opencv_test`）；在 S600 上用 OpenCV 4 也一样。
- **`GraphOptions::core = kAnyCore`：单核图的每次运行挑最闲的核。** 图为每个核各备一个描述符和一个任务，
  每次运行去本进程在途运行最少的那个核（并列时轮流）。几张这样的图各配一个 Scratch，从多个线程或流里跑，
  就会自己分摊到各个核上。`RunStats::core` 记下这次去了哪个核。Python：`Graph(core=bpurt.ANY_CORE)` 和
  `last_run["core"]`。`bpurt-run perf --cores K --any` 可以测。在 S600 上（yolo11n、yolov5x；8 张图 ×
  40 次，`bpurt_anycore_test`），每个核正好分到四分之一的运行，每个输出逐位相同，吞吐与手工分核相同
  （yolov5x 4 核：473 vs 474 次/秒）。只有一个核的板子上，`kAnyCore` 就是 0 号核。
- **`BPURT_REFUSE=a.hbm:b.hbm`** 把列出的文件（按真实路径）像别的不能跑的文件一样拒绝，原因写 "listed in
  BPURT_REFUSE"。构建在 bpurt 上、遇到 bpurt 不能跑的文件会走另一条路的程序（BCDL 和 BLLM 退回厂商运行时），
  可以用任何模型来测试这条路。
- `bpurt_desc_dump` 也输出并比较调用 SPU 代码的节点的 SPU 表。

### 变更
- **默认的 f32 MatMul 与厂商的逐位相同。** 0.1 里 `native::MatMul` 用乘加融合计算（BLLM 的 CPU 插件的
  核），与 libdnn 自己的核不逐位相同。那个核现在是 `MatMulKernel::Fused`，要显式选择；想要 0.1 的结果
  的程序设它即可。
- **ABI：** `GraphOptions` 多了一个成员（`matmul`），所以对着 0.1 编译的代码要重新编译；库的 soname 改为
  `libbpurt.so.0.2`。
- `bpurt_desc_dump` 不再比较描述符的 crc 与总大小之间的 4 个字节：那是厂商运行时不写的填充。

### 修复
- 构建树里的 Python 包（`build/python/bpurt`）随 `bpurt/__init__.py` 的修改更新；以前只在扩展模块重新链接
  时才拷贝。

## [0.1.0] — 2026-12-16

第一个版本：把 BPU 图运行时独立成一个库，让 BLLM、BCDL 和其他程序在每个进程里共用一份。

### 新增
- **运行时**（`include/bpurt/runtime.h`），只经过 libbpu —— 不用 libdnn、libhbrt4、libhbtl；可以和 libdnn
  待在同一个进程里。
  - 自己读 `.hbm` 文件（图、张量、节点、内存空间、重定位），把文件拷进 BPU 内存一次，各张图共用权重；
    超过 `LoadOptions::one_block_max` 的文件分两块加载：常量和其余部分。
  - 加载时为每个 BPU 节点生成一个 libbpu 任务描述符，之后只重复提交。
  - BPU 段之间的 CPU 节点用自己的核计算，每个都与厂商的逐位相同：quantize / dequantize、Cast、ReduceSum、
    Softmax、Resize2dBilinearNHWC、Greater、ScatterND、GatherND 和只改视图的节点；三维 f32 MatMul 用乘加
    融合（BLLM 的 CPU 插件的核）。其余的在加载时拒绝，并说明原因。
  - `Model`、`Graph`（`run()`，或 `submit()` / `wait()`）、`Buffer`（`create()`，以及用于厂商 hb_mem 分配器
    内存的 `wrap()`）、`Scratch`；运行时给行距的图像输入（`setInputStrides()`）；厂商 LLM 工具链产出的量化
    张量的 scale；任务优先级；`allocatedBytes()` 和 `shutdown()`。
  - 有意做成共享库：一个进程持有一份，它拥有 BPU 核句柄、每块 BPU 内存的记录（退出时释放）和多核图之间
    的轮转。
- **流和事件**（`include/bpurt/stream.h`）：每个流一个按顺序执行的队列，由流自己的线程清空 —— 带缓冲的图
  启动、host 函数、事件的 record 和 wait。失败会粘住并经由事件传递；`synchronize()` 报告一次。
  `RunOptions::clean_inputs` 在运行前把输入写回。`device()`：板子、它的 BPU 核数和 bpurt 在上面能跑的代码。
- **多核**：`GraphOptions::core` 把编给单核的图放到多核板子（S600）的另一个核上；放在 2 号核时，描述符与
  厂商运行时生成的逐字节相同。每核一张图、各在自己的流上，在 S600 上随核数扩展：yolov5x 32 帧，1 核
  263.8 ms，2 核 133.1 ms，4 核 68.8 ms。
- **`RunOptions::timeout_ms`** 限定一次运行每个 BPU 段的时间（0 用图的 `GraphOptions::timeout_ms`），供
  接口按调用给超时的程序使用。
- **`Model::describe()`** 也做加载时做的那些板子检查，所以板子跑不了的文件在加载之前就会说明。
  **`Model::fileDescription()`**：文件自己的描述 —— 厂商运行时 `hbDNNGetHBMDesc` 返回的内容，即它的 LLM
  工具链嵌在语言模型里的配置 —— 不加载文件就能读出，字节与 libdnn 给的相同（在 4 个文件上核对过，其中
  2 个没有描述）。
- **`version()`** 和生成的 **`bpurt/version.h`**（`BPURT_VERSION` 及其各部分）：加载的版本与编译时对着的
  版本。
- **时间线**：`BPURT_TRACE=<file.json>`（或 `traceStart()` / `traceStop()`）以 Perfetto 用的 Chrome trace
  事件格式记录每次图运行、每个 BPU 节点（每核一条轨）、每段 CPU 节点（按算子名标注），以及流的 host 函数
  和等待。关掉时每一步只多一次 relaxed 原子读。
- **Python 包**（`import bpurt`）：`Model`、`Graph`、`Buffer`、`Scratch`、`Stream`、`Event` 以及状态和
  时间线函数。输入输出是直接指向 BPU 内存的 numpy 视图，按张量自己的行距排布，由所看的缓冲保持存活；
  `Graph.__call__` 拷入输入、拷出输出。等待 BPU 的调用释放 GIL；排在流上的 Python 函数持有 GIL 运行，
  Python 异常变成流的失败。`bpurt.__version__`、`Graph.run(timeout_ms=...)`、`Model.file_description()`。
- **BPU 内存与负载**（`include/bpurt/status.h`）：`bpuMemory()`、`bpuMemoryOf()` 和 `bpuStatus()` 只读
  /proc 和 sysfs。基于它们的 BPU 监视器 **`bputop`** 不需要任何 hobot 库。
- **`bpurt-run`** 查看模型（输入、输出、CPU 算子、能否在本板运行），或用随机输入计时：延迟，以及
  `--cores` 下每核一份的吞吐。安装后它能在旁边找到 `libbpurt`（`$ORIGIN/../lib`），在 conda 环境里也一样。
- **板上测试**：`bpurt_compare`（与 libdnn 逐字节比较每个输出；计时、长时间运行、优先级和失败路径）和对
  一批模型跑它的 `tests/board_test.sh`；`bpurt_stream_test`；`bpurt_desc_dump`；`tests/test_python.py`，
  设了 `BPURT_REF_PYTHON` 时与厂商的 Python 运行时逐元素比较每个输出。
- **打包**：`find_package(bpurt)`（目标 `bpurt::bpurt`）和 pkg-config 文件。

[Unreleased]: https://github.com/ruisv/bpurt/compare/v0.3.1...HEAD
[0.3.1]: https://github.com/ruisv/bpurt/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/ruisv/bpurt/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/ruisv/bpurt/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/ruisv/bpurt/compare/ecc3a8cb9dfc776bd1b37b75f0dcc36258b8320d...v0.2.0
[0.1.0]: https://github.com/ruisv/bpurt/tree/ecc3a8cb9dfc776bd1b37b75f0dcc36258b8320d
