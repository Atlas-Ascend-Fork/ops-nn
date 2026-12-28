# CeluFp32Ladder

## 范围与来源

本贡献把团队的竞赛实现接入正式仓实验区，使用独立注册名 `CeluFp32Ladder`。原贡献者为 `sohnkee`，集成提交者为 `dhltat`；来源为[竞赛归档 PR #550](https://gitcode.com/cann/cann-ops-competitions/pull/550)。原始竞赛记录只作为来源，不能代替本次集成验证。

## 接口和计算

- 与 SeluFp32Ladder/CeluFp32Ladder 的既有 OpDef 一致，仅支持 FP32、ND，x 与 y 同形状；不声明 FP16 支持。
- 具体执行时支持 rank 0–8，rank 0 为一个标量，含零维度为空张量。负维度、元素乘积溢出、FP32 字节数超过 int64 范围均拒绝执行。动态维度只在推导阶段传递，执行 tiling 须提供具体非负 shape。
- Host 只校验元信息、计算 tiling 和启动配置；全部张量运算在 Kernel 完成。
- alpha 缺省为 1，显式传入时须有限且大于零。

`y = max(x, 0) + alpha * (exp(min(x, 0) / alpha) - 1)`。正值先钳制再求指数，避免正分支的大指数中间值。

目标为 `ascend910b`（Atlas A2）。不提供自动生成的 aclnn 接口；示例通过 `aclopCompileAndExecute` 调用注册名。最终命名和收录范围以社区需求评审为准。

## 与评审意见对应的修改

1. 删除按赛题元素数、维数或小张量固定长度选择实现的分支。调度只依赖元素总量、实际 AIV 核数、32 字节对齐和设备报告的 UB 容量；相同元素数的不同 shape 采用相同方案。
2. 先扫描负维度和零维度，再在每次乘法前检查 `dimension <= INT64_MAX / count`，最后检查 FP32 字节数。零维度无论出现在哪一轴都按空张量处理。
3. 非法 dtype、shape、属性使用正式参数错误报告；缺少执行上下文资源使用 `EZ1008`。错误码使用方式对照正式仓评审 [!15048](https://gitcode.com/cann/ops-nn/pull/15048)、[!18604](https://gitcode.com/cann/ops-nn/pull/18604)，不再只打印通用日志。

## 通用资源规划

- 从 UB 中预留 16 KiB 给向量库内部临时空间，输入与输出队列各占一块或两块，另留一块共用的比值缓冲区。单缓冲共需 3 块，双缓冲共需 5 块。
- 按单缓冲容量和总元素数决定启动核数，上限为设备可用核数。每核持有连续区间，区间起点按 8 个 FP32 元素对齐；对齐后重新计算核数，避免空核。仅最后一个核可能处理非对齐尾部。
- tile 大小向下按 32 字节对齐，并限制 DMA API 的 uint32 字节数范围。空张量启动一个空操作核，workspace 固定为零。
- 单核至少有三个双缓冲整 tile 时才启用双缓冲。填充阶段预取，稳态提前搬入下一 tile，排空阶段处理最后整块和尾块；短任务走单缓冲。阈值来自填充/计算/排空的流水结构，没有按具体 case 设置常量。
- Kernel 使用通用向量路径，不再调用固定长度的小张量近似路径；跨核写回区间互不重叠。资源策略的性能仍须在相同设备、输入及编译环境下实测，不能据此宣称所有尺寸都更快。

### Celu 的一般 alpha

Host 接受所有正有限 FP32 的 alpha，保留原值并采用相同的资源规划。正输入直接保留，负输入按以下方法计算。

- alpha 小于 FP32 最小正规数时，用 `max(x, -alpha)` 避免倒数溢出。实数近似的最大绝对误差为 alpha/e，在设备将次正规数刷新为零时，绝对误差至多为一个 FP32 最小正规数。
- 对不超过 1 的正规 alpha，将指数下界限制为 -32，避免比值溢出。此时指数舍入误差不会被 alpha 放大。
- alpha 大于 1 时，令 `z = x / alpha`。在 `[-1/16, 0]` 内用 `x * (1 + z/2 + z²/6 + z³/24 + z⁴/120)` 避免指数值减一造成的精度损失。更小的 z 从分界值继续加上 `alpha * (exp(z) - exp(-1/16))`。若倒数可能变为次正规数，改用 `(x/4) * (4/alpha)`。

## 构建及测试

```bash
bash build.sh --pkg --experimental --soc=ascend910b --ops=celu_fp32_ladder
bash build.sh --experimental --soc=ascend910b --ops=celu_fp32_ladder -u --ophost
```

新增 Host tiling UT 调用实际注册函数，覆盖标量/空张量、1/2/7/8/15/16/17 元素、尾块、20M 中间规模、相同总量不同 shape、1/32/48 核及不同 UB 容量，核对覆盖完整、无空核、UB 预算、单/双缓冲与 workspace。另覆盖负维度、rank 越界、元素/字节溢出、资源不足及 dtype 拒绝。Celu 另检查极小正数、最小正规数、1e4、1e8 和最大有限 FP32 的 alpha 传递，以及 0、负值、NaN、Inf 拒绝。设备示例对正、零及负输入使用双精度 expm1 参考值，容差为 1e-4 + 1e-4 × |参考值|。

示例复用仓库内的 `experimental/common/examples/acl_op_runner.h`，请在完整源码树中构建。安装自定义 OPP 包并设置环境后，在 Ascend 910B 上运行数值示例，与 CPU 参考结果对照。

```bash
cmake -S experimental/activation/celu_fp32_ladder/examples -B /tmp/celu_fp32_ladder-example
cmake --build /tmp/celu_fp32_ladder-example
/tmp/celu_fp32_ladder-example/test_aclop_celu_fp32_ladder 0
```

## 验证边界与评审状态

本次提交提供可执行的 Host UT 和上板数值示例。CPU 语义检查不能代替 AscendC 编译、设备向量指令精度和流水同步验证；官方 CI 必须检查本次提交，而非沿用旧提交的绿色标签。上板示例和正式精度验收未执行时，不得声称通过。

需求 [#12113](https://gitcode.com/cann/ops-nn/issues/12113) 的 SIG 评审结论及正式仓要求的真机数值验收证据仍需补齐，因此保持 WIP；不把修改代码或 CI 通过视为这些条件已满足。
