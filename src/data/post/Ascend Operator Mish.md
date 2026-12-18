---
publishDate: 2026-12-16T06:02:54Z
title: '昇腾算子开发--Mish'
excerpt: 昇腾算子 S10 挑战赛 -- Mish 
category: 技术
tags:
  - 昇腾
  - Ascend C
  - 算子开发
draft: true
---
昇腾算子挑战赛 S10 赛季 ，Mish 算子 ；CANN 9.1.0，Atlas A2（ascend910b）；排名快照 243。

## 1. 题目

![题目页](../../assets/images/posts/ascend-operator-mish/site-problem.jpg)

<p class="img-caption">题目页</p>

### 1.1 算子定义

$$
\mathrm{Mish}(x) = x \cdot \tanh(\mathrm{softplus}(x)) = x \cdot \tanh\bigl(\ln(1 + e^{x})\bigr)
$$

式中 `softplus(x) = ln(1 + eˣ)`，取值恒为正，是 ReLU 的平滑形式；
`tanh` 为双曲正切，把任意实数压缩到 (−1, 1) 区间。两者复合后再乘以 x，
得到的函数在 x 为正时接近 x，在 x 为负时取一段较小的负值。

对标实现为 `torch.nn.functional.mish`。

Mish 属于激活函数。神经网络的每一层执行加权求和，该运算是线性的，
多层线性变换的复合仍然等价于单层线性变换，因此每层之后需要插入一个非线性函数。
常见的几种激活函数中：

- `ReLU(x) = max(0, x)`，负半轴置零，计算开销最低，但负值区梯度恒为零；
- `Swish(x) = x · sigmoid(x)`，负半轴保留一段浅的负值响应；
- `Mish`，负值区更平滑，全域可导。

![Mish 与 ReLU、Swish 的对比](../../assets/images/posts/ascend-operator-mish/fig-mish.png)

<p class="img-caption">Mish 与 ReLU、Swish 的对比</p>

x 较大时 Mish 趋近于 `y = x`，x 较小时平滑趋于 0。极小值位于 x ≈ -1.1924 处，
取值 -0.30884。

### 1.2 接口与约束

| 项              | 规定                                                |
| --------------- | --------------------------------------------------- |
| 输入 x / 输出 y | 形状相同，dtype 相同                                |
| 支持 dtype      | float32、float16、bfloat16                          |
| 维度            | 0 至 8 维任意 shape，动态 shape，编译期不确定维度值 |
| 元素总数        | N ∈ [1, 2³¹]，要求使用 64 位索引与地址           |
| 属性参数        | 无                                                  |

其中两项对实现方式有直接影响。

**动态 shape** 指编译算子时不知道具体的维度取值，实际尺寸在每次调用时由上层框架传入。
切分参数因此不能写成常量，必须在每次调用时由 Host 侧重新计算。
Mish 为逐元素运算，各元素互不影响，维度如何划分不影响计算结果，
内部按一维连续数据处理，只关心元素总数。

**元素总数上限 2³¹** 约为 21.5 亿。32 位有符号整数的上限是 2³¹ − 1，
按元素计数的中间量会越界，按字节计算的地址偏移越界更早，因此索引与地址需使用 64 位。

另有三条约束：

- 必须采用数值稳定的实现，避免中间量溢出；
- 大 shape 场景须利用多核并行；
- 不得针对特定 shape 做特化，评测用例不公开。

### 1.3 精度判定与特殊值

![精度要求与特殊值规则](../../assets/images/posts/ascend-operator-mish/site-spec.jpg)

<p class="img-caption">精度要求与特殊值规则</p>

精度按逐元素判定：

$$
|\text{actual} - \text{golden}| \le \text{atol} + \text{rtol} \cdot |\text{golden}|
$$

golden 指参考实现的输出，atol 为绝对容差，rtol 为相对容差。
判定式同时容纳两种误差：golden 数值较大时相对项占主导，接近零时绝对项占主导。
不满足该式的元素比例不超过 1% 即判定通过。

三种 dtype 的容差相差两个数量级：

| dtype    | atol              | rtol              |
| -------- | ----------------- | ----------------- |
| float32  | 1.53e-5 (2⁻¹⁶) | 9.77e-4 (2⁻¹⁰) |
| float16  | 1.95e-3 (2⁻⁹)   | 1.95e-3 (2⁻⁹)   |
| bfloat16 | 1.56e-2 (2⁻⁶)   | 1.56e-2 (2⁻⁶)   |

与实现直接相关的特殊值规则有三条：`x = -0.0` 输出 `-0.0`；`mish(-inf) = NaN`；
`mish(NaN) = NaN`。

## 2. 硬件模型与工程结构

### 2.1 两级存储

昇腾 NPU 的编程模型与 GPU 对应如下：

| NVIDIA        | 昇腾                             |
| ------------- | -------------------------------- |
| GPU           | NPU                              |
| CUDA          | CANN                             |
| CUDA C++      | Ascend C                         |
| Shared Memory | UB（Unified Buffer，统一缓冲区） |
| Global Memory | GM（Global Memory）              |

GM 是板上显存，容量以 GB 计，访问延迟高。UB 是核内的片上缓冲，容量 192 KB，
访问延迟低。向量指令的操作数必须位于 UB，GM 上的数据需先搬入。
搬运由专门的单元完成，MTE2 负责 GM 到 UB，MTE3 负责 UB 到 GM。
算子的基本结构因此固定为搬入、计算、搬出三段。UB 容量不足以容纳完整张量，
需要分块循环，每轮处理一块。

### 2.2 多核

Atlas A2 具有数十个向量核。核函数由每个核各执行一次，代码完全相同，
各核通过 `GetBlockIdx()` 读取自己的编号，据此算出负责的数据区间。
该机制与 CUDA 的 `blockIdx.x` 相同。

### 2.3 两侧代码

Host 侧运行于 CPU，在每次调用算子时执行一次，确定核数、每核份额与每轮搬运量，
把这些参数写入一个结构体传给 Device 侧。Device 侧运行于 NPU，执行实际计算。

平台提供的工程模板结构为：

```
op_host/
  mish_def.cpp          算子定义：名称、输入输出、支持的 dtype
  mish_infershape.cpp   形状推导
  mish_tiling.cpp       切分策略
op_kernel/
  mish.cpp              核函数入口
  mish.h                实现
  mish_tiling_data.h    Host 传递给 Device 的参数结构体
  mish_tiling_key.h     编译期分支开关
```

模板中 `mish.h` 为一组 `// TODO` 占位。`mish_def.cpp` 声明支持的三种 dtype 与目标硬件。
`mish_infershape.cpp` 在图编译阶段由框架调用，用于推导输出张量的形状。
Mish 的输出形状与输入相同，实现为一行：

```cpp
*y = *x;
```

内部计算将多维数组按一维连续数据处理，但对外声明的形状必须原样保留，
0 维标量保持 0 维，否则下游算子会按错误的形状分配内存。

### 2.4 实现的整体结构

完整实现由三部分组成：

1. Host 侧根据元素总数和硬件参数算出核数、每核份额、每轮搬运量，并选定一个 kernel 变体；
2. Device 侧每个核按参数循环执行搬入、计算、搬出；
3. 计算部分按 dtype 分为三条编译期路径。

## 3. 计算式化简

Mish 的定义式包含三个超越函数：`exp`、`ln`、`tanh`。
超越函数指不能由有限次四则运算表示的函数，硬件上通常由多条指令或查表近似实现，
开销比加减乘高一个数量级。

Ascend C 的向量指令集提供 `Exp`、`Add`、`Mul`、`Div`、`Mins` 等基础运算，
不提供 `Ln` 与 `Tanh`。即便提供，连续调用三次超越函数的开销也无法接受。

### 3.1 恒等变形

目标是把整个表达式改写为只含一次 `eˣ` 的四则运算。设 `t = eˣ`。

`tanh` 的定义为

$$
\tanh(s) = \frac{e^{s} - e^{-s}}{e^{s} + e^{-s}}
$$

分子分母同乘 `eˢ`，消去负指数：

$$
\tanh(s) = \frac{e^{2s} - 1}{e^{2s} + 1}
$$

这一步的作用是把 `tanh` 表示为 `e²ˢ` 的有理函数。代入 `s = ln(1+t)`，
由 `ln` 与 `exp` 互为反函数：

$$
e^{s} = 1 + t, \qquad e^{2s} = (1+t)^{2} = 1 + 2t + t^{2}
$$

于是

$$
\tanh(s) = \frac{(1 + 2t + t^{2}) - 1}{(1 + 2t + t^{2}) + 1} = \frac{t^{2} + 2t}{t^{2} + 2t + 2}
$$

令 `p = t(t+2) = t² + 2t`，分母即 `p + 2`：

$$
\tanh(\ln(1+t)) = \frac{p}{p+2}
$$

代回原式：

$$
\mathrm{Mish}(x) = x \cdot \frac{p}{p+2}, \qquad t = e^{x},\quad p = t(t+2)
$$

`ln` 与 `tanh` 被消去，只保留一次 `exp`。

### 3.2 指令序列

`mish.h` 中的 `eval` 函数：

```cpp
AscendC::Mins(tmp, x, cap, n);   // tmp = min(x, cap)，封顶
AscendC::Exp (tmp, tmp, n);      // tmp = e^tmp = t
AscendC::Adds(y,   tmp, two, n); // y   = t + 2
AscendC::Mul (tmp, tmp, y,   n); // tmp = t(t+2) = p
AscendC::Adds(y,   tmp, two, n); // y   = p + 2
AscendC::Div (tmp, tmp, y,   n); // tmp = p/(p+2)
AscendC::Mul (y,   x,   tmp, n); // y   = x · tmp，乘数为原始的 x
```

`x`、`y`、`tmp` 是 UB 上长度为 n 的向量，`cap` 与 `two` 是标量常数，
每条指令对 n 个元素并行执行。`y` 在中间步骤被当作暂存使用，最后一条指令写入最终结果。

指令命名上，`Adds` 与 `Muls` 末尾的 s 表示 scalar，语义为向量各元素与一个常数运算；
不带 s 的 `Add`、`Mul`、`Div` 为两个向量的逐元素运算。

全部开销为一次 Exp、两次加常数、两次乘、一次除。

### 3.3 等价性验证

以 double 精度对两式取值比对：

| x    | `x·tanh(ln(1+eˣ))` | `x·p/(p+2)`   | 差       |
| ---- | ---------------------- | ---------------- | -------- |
| −10 | −0.000453988992       | −0.000453988992 | 0        |
| −3  | −0.145647461276       | −0.145647461276 | 0        |
| −1  | −0.303401461374       | −0.303401461374 | 5.6e−17 |
| 0    | 0                      | 0                | 0        |
| 1    | 0.865098388267         | 0.865098388267   | 0        |
| 3    | 2.986535004968         | 2.986535004968   | 0        |
| 8    | 7.999998200645         | 7.999998200645   | 0        |

差值位于 double 末位，两式等价。该化简是全部改动中收益最大的一项。

## 4. 指数溢出与饱和截断

化简后只剩一次 `exp`，但 `exp` 本身会溢出。

### 4.1 溢出范围

式中 `p = t(t+2) ≈ t² = e^(2x)`，输入为任意实数，x 增大时 p 迅速超出表示范围。
由 `e^(2x) < 最大值` 解出上界：

| dtype   | 最大可表示值 | 要求 x <             |
| ------- | ------------ | -------------------- |
| float16 | 65504        | ln(65504)/2 ≈ 5.55  |
| float32 | 3.4e38       | ln(3.4e38)/2 ≈ 44.3 |

一旦溢出，`p` 变为 `inf`，后续 `p/(p+2)` 即 `inf/inf`，结果为 `NaN`。
对于 float16，x 超过 5.55 就会触发，而激活函数的输入完全可能落在这个范围之外。

### 4.2 封顶

在取指数前先把输入截断：

```cpp
const T cap = NativeHalf<T>::value ? 5.0f : 12.0f;
AscendC::Mins(tmp, x, cap, n);
```

`Mins` 为与常数比较取较小值。float16 封顶 5，float32 封顶 12。
float16 取 5 而非 5.55，是为 `p = t(t+2)` 略大于 `t²` 以及后续的加 2 留出余量：
`t = e⁵ = 148.41`，`p = 22 323`，距 65504 仍有空间。

### 4.3 截断为何不影响结果

依据是 `p/(p+2)` 的饱和速度。p 随 x 指数增长，比值 `p/(p+2)` 迅速趋近 1，
在封顶位置处与 1 的差距已经小于该 dtype 能分辨的最小相对差异。

这个最小相对差异即机器 epsilon，指 1 与大于 1 的最小可表示数之差：
float16 为 2⁻¹¹ ≈ 4.88e−4，float32 为 2⁻²⁴ ≈ 5.96e−8。
两个数的相对差异小于 eps 时，在该格式下舍入到同一个值。

![封顶引入的偏差与各精度 eps 的关系](../../assets/images/posts/ascend-operator-mish/fig-saturate.png)

<p class="img-caption">封顶引入的偏差与各精度 eps 的关系</p>

| dtype   | cap | t = e^cap | p = t(t+2) | p/(p+2)      | 1 − p/(p+2) | eps      |
| ------- | --- | --------- | ---------- | ------------ | ------------ | -------- |
| float16 | 5   | 148.41    | 22 323     | 0.999910     | 9.0e−5      | 4.88e−4 |
| float32 | 12  | 162 755   | 2.65e10    | 0.9999999999 | 7.6e−11     | 5.96e−8 |

两种情形下偏差均低于该精度的最小可分辨差一个数量级，舍入后不可见。
float32 取 12 而非接近上界的 44，原因相同：x = 12 处比值已经饱和到不可分辨，
继续增大没有收益，而留出的余量可以避免中间量接近上限。

### 4.4 大输入下的正确性

截断的是指数的输入，不是最终的乘数。最后一次乘法用的是未经修改的原始 x：

```cpp
AscendC::Mul(y, x, tmp, n);   // 乘数为 x，而非 min(x, cap)
```

x = 1000 时 `p/(p+2)` 取值 1.0，结果为 1000，与 `Mish(1000) ≈ 1000` 一致。
若此处误用截断后的值，结果会变成 12，与正确值相差两个数量级。

此类处理称为饱和截断：函数越过某一阈值后取值不再变化，输入即可截断。
其代价为一条 `Mins` 指令，不引入分支。

## 5. 特殊值的处理

封顶解决了上溢。输入中的特殊值还需要单独确认，有两类。

**带符号零。** IEEE 754 的浮点数由符号位、指数位与尾数位组成，
`+0.0` 与 `−0.0` 的符号位不同，是两个不同的值，尽管比较运算判定相等。
`x = -0.0` 的输出应为 `-0.0`。

按指令序列推导：`x = −0.0` → `min(−0.0, 12) = −0.0` → `e^(−0.0) = 1.0` → `p = 1×3 = 3`
→ `3/5 = 0.6` → `y = (−0.0) × 0.6 = −0.0`。乘法的符号由两个乘数的符号位异或决定，
因此符号得以保留。

**NaN 与负无穷。** NaN 表示无效结果，参与任何运算的结果仍为 NaN，具有传播性。
最后一次乘法的乘数为原始 x，输入 NaN 必然输出 NaN，无需特判。
`mish(-inf)` 的推导为：`e^(-inf) = 0`，`p = 0`，`0/2 = 0`，`-inf × 0 = NaN`，与规定一致。

## 6. 数据类型分支

以上计算在三种 dtype 上的执行方式并不相同。

### 6.1 TilingKey 机制

同一个算子可以编译出多个 kernel 变体。Host 侧在计算切分参数时一并返回一个整数键，
运行时据此选择对应的变体。该键在编译期作为模板参数展开，各变体内部不含运行时判断。

本实现按数据类型划分：

```cpp
#define MISH_TPL_SCH_MODE_0 0   // float16
#define MISH_TPL_SCH_MODE_1 1   // float32
#define MISH_TPL_SCH_MODE_2 2   // bfloat16
```

`mish.cpp` 据此选择模板实例：

```cpp
if constexpr (schMode == MISH_TPL_SCH_MODE_0) {
    mish_device::MishKernel<half> op;        op.run(...);
} else if constexpr (schMode == MISH_TPL_SCH_MODE_1) {
    mish_device::MishKernel<float> op;       op.run(...);
} else if constexpr (schMode == MISH_TPL_SCH_MODE_2) {
    mish_device::MishKernel<bfloat16_t> op;  op.run(...);
}
```

`if constexpr` 是 C++17 的编译期条件语句，条件在编译期求值，不成立的分支不生成代码。
三个分支因此编译为三份独立的机器码。

### 6.2 三条路径

| dtype    | 计算精度     | cap | 说明                               |
| -------- | ------------ | --- | ---------------------------------- |
| float32  | float32      | 12  | 直接计算                           |
| float16  | float16 原生 | 5   | half 向量指令吞吐为 float32 的两倍 |
| bfloat16 | 升至 float32 | 12  | 计算前后各一次 `Cast`            |

float16 走原生路径的收益来自吞吐：向量单元一次处理固定的字节数，
2 字节的 half 一次能处理的元素数是 float32 的两倍。

bfloat16 不能复用 float16 路径。两者同为 2 字节，但位分配不同：

|        | float16       | bfloat16       |
| ------ | ------------- | -------------- |
| 尾数位 | 10            | 7              |
| 指数位 | 5，最大 65504 | 8，最大 3.4e38 |

尾数位决定有效数字的位数。bfloat16 仅有 7 位尾数，`p` 与 `p+2` 这两个数值相近的量
在相减相除时损失过大，精度不足，需要升到 float32 计算。
而模板按 `sizeof(T) == 2` 分支时两种类型会被归为一类，因此在 `mish_tiling_key.h` 中标注：

```cpp
#define MISH_TPL_SCH_MODE_2 2   // BF16 must not run a binary16 specialization.
```

三条路径共用同一套切分逻辑与循环结构，差别只在计算精度与 cap 取值。

## 7. 切分策略

输入可能有上亿个元素，UB 只有 192 KB，单核也无法独立承担。切分要回答三个问题：
启动多少个核、每个核负责多少元素、每个核每轮往 UB 搬多少元素。

`mish_tiling.cpp` 将这部分逻辑抽取为纯函数 `makeSchedule`，输入为元素总数、
单元素字节数、可用核数与 UB 容量，输出为核数与两个份额。抽成纯函数后，
它可以在没有加速卡的环境下单独做单元测试。

策略参数如下：

```cpp
uint32_t minElemsPerCore = 1024;   // 开核的最小份额
uint32_t maxTileElems    = 8192;   // 每轮搬运上限
uint32_t reserveBytes    = 8192;   // UB 预留
```

`minElemsPerCore` 的作用是避免为很少的数据启动过多核：启动核本身有开销，
元素数不足时多核反而更慢。

### 7.1 对齐粒度

调度组取 256 字节输入：

```cpp
const uint32_t group  = 256u / itemBytes;   // float16 为 128 元素，float32 为 64 元素
const uint64_t groups = ceilDiv(n, group);  // 向上取整的除法
```

256 字节同时满足两个约束：它是 32 字节的整数倍，32 字节是一次 DMA 搬运的最小单位；
它也等于向量单元一次操作的宽度，向量单元单次处理 64 个 float32，即 256 字节。
按 256 字节对齐后，搬运与计算两侧都不会出现需要额外处理的残块。

### 7.2 核数与每核份额

```cpp
const uint64_t wanted  = ceilDiv(n, minElemsPerCore);          // 按最小份额估算需要的核数
const uint64_t bounded = wanted < maxAiv ? wanted : maxAiv;    // 不超过硬件可用核数
const uint64_t span    = ceilDiv(groups, bounded) * group;     // 每核份额，对齐到 group
result.blockDim = ceilDiv(n, span);                            // 由份额倒推实际核数
```

最后一行倒推核数，是因为份额向上取整后可能出现分不到数据的核，直接少启动。

各核份额相同，仅末尾区间被截短。该设计使 Device 侧确定起点只需一次乘法
`begin = GetBlockIdx() * span`，无需查表，也无需调用 `GetBlockNum()`。

### 7.3 每轮搬运量

每轮搬运量受 UB 容量限制，由容量倒推：

```cpp
const uint64_t usable = ubBytes - reserveBytes;
uint64_t cap = usable / 20u;
```

常数 20 是单个元素在 UB 中占用字节数的上界。逐项计算：

- float32：输入缓冲 4 字节 × 2 块 = 8，输出缓冲 4 字节 × 2 块 = 8，
  一块 float32 临时区 4，合计 20。乘 2 是因为启用了双缓冲，见第 8 节。
- bfloat16：输入缓冲 2 × 2 = 4，输出缓冲 2 × 2 = 4，三块 float32 临时区 12，合计 20。
  bfloat16 需要三块临时区，分别存放升位后的输入、结果与中间量。

两种情形取值相同，单一常数即可覆盖全部分支。

其后另有三处封顶，取值不超过 `maxTileElems`、不超过本核份额、不超过单次搬运上限：

```cpp
if (cap > 2097151u / itemBytes) cap = 2097151u / itemBytes;
```

`2097151 = 2²¹ − 1` 是 `DataCopyPad` 指令中块长度字段的位宽上限，
单次搬运不超过 2 MB。当前参数下不会触及该上限，保留该检查用于防御超出预期的配置。

元素总数上限为 2³¹，Host 侧据此做范围检查，Device 侧偏移量使用 `uint64_t`。

## 8. 核内实现

切分参数确定后，Device 侧按参数循环执行。

### 8.1 缓冲管理

Device 侧采用框架提供的队列与缓冲抽象：

```cpp
AscendC::TQue<AscendC::QuePosition::VECIN,  1> inQ_;   // 输入队列
AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQ_;  // 输出队列
AscendC::TBuf<AscendC::TPosition::VECCALC>     work_;  // 临时计算区
```

`VECIN`、`VECOUT`、`VECCALC` 分别标记 UB 中用于输入、输出与中间计算的区域。
`TQue` 是缓冲队列，配套四个操作：`AllocTensor` 取一块空闲缓冲，
`EnQue` 把填好的缓冲放入队列，`DeQue` 取出已填充的缓冲，`FreeTensor` 归还。

搬运单元与计算单元是独立的硬件，并行工作，彼此之间需要同步，
否则会出现计算读取尚未搬完的数据。框架从上述四个操作推断数据依赖，
自动插入同步指令，无需手工管理。

### 8.2 主循环

```cpp
for (uint64_t offset = 0; offset < len; offset += tile_) {
    const uint32_t n = ...;
    copyIn(offset, n);
    compute(n);
    copyOut(offset, n);
}
```

`len` 是本核负责的元素数，`tile_` 是每轮搬运量，末轮可能不满。

### 8.3 双缓冲

单块缓冲时，搬运与计算只能轮流进行，总时间是两者之和。
分配两块缓冲交替使用，一块在被计算时另一块在被填充，两者重叠，
总时间接近两者中的较大值。

实现上只需把缓冲块数从 1 改为 2：

```cpp
const uint32_t buffers = len > tile_ ? 2u : 1u;  // 需多轮循环时配置两块
pipe.InitBuffer(inQ_,  buffers, pitchBytes);
pipe.InitBuffer(outQ_, buffers, pitchBytes);
```

只有一轮循环时不存在重叠的机会，配置两块只会浪费 UB，因此按 `len > tile_` 判断。

以手写静态双槽事件替代框架同步、减少同步指令数量的尝试未带来评分变化。
该算子的瓶颈不在同步开销。

同赛季的 BesselI0e 与 Dot 两题中手写 UB 地址与事件有明确收益，
两题的计算密度与访存模式与本题不同，结论不可直接迁移。

## 9. 访存对齐

缓冲的大小与起始地址还会影响访存效率。

UB 在物理上划分为 16 条并行通道，称为 bank。地址每 32 字节切换一条通道，
512 字节构成一个完整周期。并发访问落在不同 bank 上可以并行执行，
落在同一条上则需串行，称为 bank conflict。

每块缓冲在 UB 中占一段连续地址，相邻两块起始地址之间的间隔称为跨度（pitch）。
把输入输出的跨度对齐到一个完整周期，再把共用的临时计算区错开半个周期：

```cpp
const uint32_t pitchBytes = (tile_ * sizeof(T) + 511u) & ~511u;   // 对齐到 512 B
pipe.InitBuffer(inQ_,  buffers, pitchBytes);
pipe.InitBuffer(outQ_, buffers, pitchBytes);
pipe.InitBuffer(work_, tile_ * sizeof(T) + 256u);                 // 额外申请 256 B
```

临时区使用时跳过起始的 256 字节，即半个周期：

```cpp
auto tmp = work_.Get<half>()[128];    // 128 个 half  = 256 字节
auto tmp = work_.Get<float>()[64];    //  64 个 float = 256 字节
```

输入缓冲从周期起点开始，临时区从周期中点开始，读取输入与写入临时区并发时，
两者不落在同一条 bank 上。

表达式 `(x + 511) & ~511` 是向上取整到 512 的倍数。512 是 2 的幂，
`& ~511` 相当于清除低 9 位，开销低于除法。

该项单独带来的评分变化为 0.02 分，接近测量噪声。

## 附录 源码

工程目录中与实现相关的是 `op_host/` 和 `op_kernel/` 两个子目录，其余为平台模板自带的
构建与测试脚手架：

```
code/
├── op_host/
│   ├── mish_def.cpp          算子定义，模板原样
│   ├── mish_infershape.cpp   形状推导
│   ├── mish_tiling.cpp       切分策略
│   └── CMakeLists.txt
├── op_kernel/
│   ├── mish.cpp              核函数入口
│   ├── mish.h                kernel 实现
│   ├── mish_tiling_data.h    传参结构体，模板原样
│   ├── mish_tiling_key.h     编译期键
│   └── CMakeLists.txt
├── samples/                  参考实现与一个可见测试点
├── examples/                 NPU 端到端测试
├── tests/ut/                 单元测试脚手架
├── build.sh
└── CMakeLists.txt
```

### mish_tiling.cpp

Host 侧。`mish_host` 命名空间内是不依赖框架类型的切分计算，`optiling` 命名空间内是
与框架对接的部分：取平台参数、按 dtype 选键、填写传给 Device 的结构体。

```cpp
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/mish_tiling_data.h"
#include "../op_kernel/mish_tiling_key.h"

#include <stdint.h>

namespace mish_host {

struct MishPlan {
    uint64_t elements;
    uint64_t baseElems;
    uint32_t extraCores;
    uint32_t tileElems;
};

struct Policy {
    uint32_t minElemsPerCore = 1024;
    uint32_t maxTileElems    = 8192;
    uint32_t reserveBytes    = 8192;
};

struct Schedule {
    MishPlan plan{};
    uint32_t blockDim = 0;
};

inline uint64_t ceilDiv(uint64_t n, uint64_t d) {
    return n / d + static_cast<uint64_t>(n % d != 0);
}

inline Schedule makeSchedule(uint64_t n, uint32_t itemBytes, uint32_t maxAiv,
                             uint64_t ubBytes, Policy policy = {}) {
    if (n == 0 || n > (1ULL << 31) || (itemBytes != 2 && itemBytes != 4) ||
        maxAiv == 0 || policy.minElemsPerCore == 0 ||
        ubBytes <= policy.reserveBytes) {
        return {};
    }

    const uint32_t group   = 256u / itemBytes;
    const uint64_t groups  = ceilDiv(n, group);
    const uint64_t wanted  = ceilDiv(n, policy.minElemsPerCore);
    const uint64_t bounded = wanted < maxAiv ? wanted : maxAiv;
    const uint64_t span    = ceilDiv(groups, bounded) * group;

    const uint64_t usable = ubBytes - policy.reserveBytes;
    uint64_t cap = usable / 20u;
    if (cap > policy.maxTileElems)   cap = policy.maxTileElems;
    if (cap > span)                  cap = span;
    if (cap > 2097151u / itemBytes)  cap = 2097151u / itemBytes;
    cap -= cap % group;
    if (cap < group) return {};

    Schedule result;
    result.plan.elements   = n;
    result.plan.baseElems  = span;
    result.plan.extraCores = 0;
    result.plan.tileElems  = static_cast<uint32_t>(cap);
    result.blockDim        = static_cast<uint32_t>(ceilDiv(n, span));
    return result;
}

}  // namespace mish_host

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context,
                                       uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MishTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* shapeInfo = context->GetInputShape(0);
    const auto* desc      = context->GetInputDesc(0);
    if (shapeInfo == nullptr || desc == nullptr) return ge::GRAPH_FAILED;
    const auto& shape = shapeInfo->GetStorageShape();
    if (shape.GetDimNum() > 8) return ge::GRAPH_FAILED;

    uint64_t n = 1;
    constexpr uint64_t maxElements = 1ULL << 31;
    for (size_t d = 0; d < shape.GetDimNum(); ++d) {
        const int64_t dim = shape.GetDim(d);
        if (dim <= 0 || n > maxElements / static_cast<uint64_t>(dim))
            return ge::GRAPH_FAILED;
        n *= static_cast<uint64_t>(dim);
    }

    uint32_t itemBytes;
    uint64_t key;
    switch (desc->GetDataType()) {
        case ge::DT_FLOAT16:
            itemBytes = 2;
            key = GET_TPL_TILING_KEY(MISH_TPL_SCH_MODE_0);
            break;
        case ge::DT_FLOAT:
            itemBytes = 4;
            key = GET_TPL_TILING_KEY(MISH_TPL_SCH_MODE_1);
            break;
        case ge::DT_BF16:
            itemBytes = 2;
            key = GET_TPL_TILING_KEY(MISH_TPL_SCH_MODE_2);
            break;
        default:
            return ge::GRAPH_FAILED;
    }

    uint64_t ubSize  = 0;
    int64_t  coreNum = 0;
    if (GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS ||
        coreNum <= 0 || GetWorkspaceSize(context) != ge::GRAPH_SUCCESS)
        return ge::GRAPH_FAILED;

    const auto s = mish_host::makeSchedule(n, itemBytes,
                                           static_cast<uint32_t>(coreNum), ubSize);
    if (!s.blockDim) return ge::GRAPH_FAILED;

    MishTilingData* t = context->GetTilingData<MishTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, t);
    t->totalNum    = static_cast<int64_t>(n);
    t->blockFactor = static_cast<int64_t>(s.plan.baseElems);
    t->ubFactor    = static_cast<int64_t>(s.plan.tileElems);
    context->SetTilingKey(key);
    context->SetBlockDim(s.blockDim);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMish([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct MishCompileInfo {};

IMPL_OP_OPTILING(Mish).Tiling(MishTilingFunc)
                      .TilingParse<MishCompileInfo>(TilingParseForMish);

}  // namespace optiling
```

### mish.cpp

核函数入口。按编译期键实例化对应的 `MishKernel`。

```cpp
#include "mish.h"

template <uint32_t schMode>
__global__ __aicore__ void mish(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    REGISTER_TILING_DEFAULT(MishTilingData);
    GET_TILING_DATA_WITH_STRUCT(MishTilingData, tilingData, tiling);
    (void)workspace;

    AscendC::TPipe pipe;
    if constexpr (schMode == MISH_TPL_SCH_MODE_0) {
        mish_device::MishKernel<half> op;
        op.run(x, y, tilingData, pipe);
    } else if constexpr (schMode == MISH_TPL_SCH_MODE_1) {
        mish_device::MishKernel<float> op;
        op.run(x, y, tilingData, pipe);
    } else if constexpr (schMode == MISH_TPL_SCH_MODE_2) {
        mish_device::MishKernel<bfloat16_t> op;
        op.run(x, y, tilingData, pipe);
    }
}
```

### mish.h

Device 侧实现。`eval` 是七条指令的计算本体，`MishKernel` 负责缓冲分配与三段式循环。

```cpp
#pragma once
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mish_tiling_data.h"
#include "mish_tiling_key.h"

namespace mish_device {

template<class T> struct NativeHalf { static constexpr bool value = false; };
template<>        struct NativeHalf<half> { static constexpr bool value = true; };

template<class T>
__aicore__ inline void eval(AscendC::LocalTensor<T> y,
                            AscendC::LocalTensor<T> x,
                            AscendC::LocalTensor<T> tmp,
                            uint32_t n) {
    const T cap = static_cast<T>(NativeHalf<T>::value ? 5.0f : 12.0f);
    const T two = static_cast<T>(2.0f);
    AscendC::Mins(tmp, x, cap, n);
    AscendC::Exp(tmp, tmp, n);
    AscendC::Adds(y, tmp, two, n);
    AscendC::Mul(tmp, tmp, y, n);
    AscendC::Adds(y, tmp, two, n);
    AscendC::Div(tmp, tmp, y, n);
    AscendC::Mul(y, x, tmp, n);
}

template <typename T>
class MishKernel {
    AscendC::GlobalTensor<T> xGm_, yGm_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1>  inQ_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQ_;
    AscendC::TBuf<AscendC::TPosition::VECCALC>     work_;
    uint32_t tile_    = 0;
    uint32_t fpPitch_ = 0;

    __aicore__ inline void copyIn(uint64_t offset, uint32_t n) {
        auto x = inQ_.AllocTensor<T>();
        if ((n * sizeof(T)) % 32 == 0) {
            AscendC::DataCopy(x, xGm_[offset], n);
        } else {
            AscendC::DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<T> pad{};
            AscendC::DataCopyPad(x, xGm_[offset], p, pad);
        }
        inQ_.EnQue<T>(x);
    }

    __aicore__ inline void compute(uint32_t n) {
        auto x = inQ_.DeQue<T>();
        auto y = outQ_.AllocTensor<T>();
        if constexpr (NativeHalf<T>::value) {
            auto tmp = work_.Get<half>()[128];
            eval(y, x, tmp, n);
        } else if constexpr (sizeof(T) == sizeof(float)) {
            auto tmp = work_.Get<float>()[64];
            eval(y, x, tmp, n);
        } else {
            auto xf  = work_.Get<float>();
            auto yf  = xf[fpPitch_];
            auto tmp = xf[2u * fpPitch_ + 64u];
            AscendC::Cast(xf, x, AscendC::RoundMode::CAST_NONE, n);
            eval(yf, xf, tmp, n);
            AscendC::Cast(y, yf, AscendC::RoundMode::CAST_RINT, n);
        }
        inQ_.FreeTensor<T>(x);
        outQ_.EnQue<T>(y);
    }

    __aicore__ inline void copyOut(uint64_t offset, uint32_t n) {
        auto y = outQ_.DeQue<T>();
        if ((n * sizeof(T)) % 32 == 0) {
            AscendC::DataCopy(yGm_[offset], y, n);
        } else {
            AscendC::DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            AscendC::DataCopyPad(yGm_[offset], y, p);
        }
        outQ_.FreeTensor<T>(y);
    }

public:
    __aicore__ inline MishKernel() {}

    __aicore__ inline void run(GM_ADDR x, GM_ADDR y, const MishTilingData& p,
                               AscendC::TPipe& pipe) {
        constexpr uint32_t group = 256u / sizeof(T);
        const uint64_t elements = static_cast<uint64_t>(p.totalNum);
        const uint64_t span     = static_cast<uint64_t>(p.blockFactor);
        const uint64_t begin    = static_cast<uint64_t>(AscendC::GetBlockIdx()) * span;
        if (begin >= elements || p.ubFactor <= 0) return;

        const uint64_t left = elements - begin;
        const uint64_t len  = span < left ? span : left;
        tile_ = (static_cast<uint32_t>(p.ubFactor) + group - 1) / group * group;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + begin, len);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + begin, len);

        const uint32_t buffers = len > tile_ ? 2u : 1u;
        const uint32_t pitchBytes =
            (tile_ * static_cast<uint32_t>(sizeof(T)) + 511u) & ~511u;
        pipe.InitBuffer(inQ_,  buffers, pitchBytes);
        pipe.InitBuffer(outQ_, buffers, pitchBytes);
        if constexpr (NativeHalf<T>::value || sizeof(T) == sizeof(float)) {
            pipe.InitBuffer(work_, tile_ * sizeof(T) + 256u);
        } else {
            fpPitch_ = (tile_ + 127u) & ~127u;
            pipe.InitBuffer(work_, (2u * fpPitch_ + tile_) * sizeof(float) + 256u);
        }

        for (uint64_t offset = 0; offset < len; offset += tile_) {
            const uint64_t rem = len - offset;
            const uint32_t n   = rem >= tile_ ? tile_ : static_cast<uint32_t>(rem);
            copyIn(offset, n);
            compute(n);
            copyOut(offset, n);
        }
    }
};

}  // namespace mish_device
```
