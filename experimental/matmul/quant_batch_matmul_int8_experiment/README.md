# QuantBatchMatmulInt8Experiment

## 产品支持情况

| 产品 | 配置 |
| --- | --- |
| Atlas A2 训练系列产品 | `ascend910b` |
| Atlas A3 训练系列产品 | `ascend910_93` |

## 功能说明

独立的二维 INT8 矩阵乘实验实现：以 INT32 累加，按输出列和输入行分别缩放，最终转换为 BF16。
记 `A = op(x1)`、`B = op(x2)`，则 `y[m,n] = BF16(sum_k(A[m,k] * B[k,n]) * scale[n] * pertoken_scale[m])`。
当 `scale` 长度为 1 时，所有列使用同一个值。

## 参数说明

| 名称 | 输入/输出 | 必选/可选 | 类型 | ND 形状 / 默认值 |
| --- | --- | --- | --- | --- |
| `x1` | 输入 | 必选 | INT8 | 不转置 `[M,K]`，转置 `[K,M]` |
| `x2` | 输入 | 必选 | INT8 | 不转置 `[K,N]`，转置 `[N,K]` |
| `scale` | 输入 | 必选 | FLOAT | `[N]` 或 `[1]` |
| `pertoken_scale` | 输入 | 必选 | FLOAT | `[M]` |
| `y` | 输出 | 必选 | BF16 | `[M,N]` |
| `transpose_x1` | 属性 | 可选 | BOOL | `false` |
| `transpose_x2` | 属性 | 可选 | BOOL | `false` |

## 约束说明

- 仅支持二维连续 ND 输入；`M/N/K` 均为正整数，两个矩阵的 K 一致，Matmul tiling 的维度不得超出 INT32 表示范围。
- 调用者应确保整数点积不会溢出 INT32；本实现没有额外的饱和累加或溢出检测语义。
- 这是独立的实验算子，不是标准 `QuantBatchMatmulV3` 的别名，也不替换该标准算子的完整接口。
  不提供 offset、bias、batch 广播或运行时 dtype 选择；需要这些能力时使用标准算子。
- 独立注册名避免仅靠大小写区分；现有针对标准 `QuantBatchMatmulV3` 的融合 pass、银行管理和 ONNX 插件不应匹配此实验接口。
- 本 PR 的矩阵计算与调度来自 #12301 原实现，接口整理不改变 INT8 点积、缩放及 BF16 输出算法。

## 调用说明

本实现提供 GE/ACL 单算子入口，示例通过 `aclopCompileAndExecute("QuantBatchMatmulInt8Experiment", ...)` 调用。
`ACLNNTYPE aclnn_exclude` 表示本目录不生成 aclnn 包装接口；没有可调用的 `aclnnQuantBatchMatmulInt8Experiment` 符号。
不能只把示例改名为 `test_aclnn_*` 就当作已有 aclnn 接口。

先安装与设备匹配的 CANN Toolkit、算子开发依赖及构建生成的 OPP 包，执行 Toolkit 的
`set_env.sh`，并按 OPP 安装说明加载其环境。`ASCEND_HOME_PATH` 必须指向所用 Toolkit，
自定义 OPP 包须在当前运行环境的算子搜索路径内。随后在本算子目录执行：

```bash
bash examples/run.sh --help
bash examples/run.sh --build-only
bash examples/run.sh 0
```

最后一项的 `0` 是设备编号；成功输出 `QuantBatchMatmulInt8Experiment example passed`，构建、运行或精度核对失败时返回非零状态。
不使用仓库 `--run_example` 对 `test_aclnn_*` 的自动发现入口；`examples/run.sh` 是该 ACL 示例的明确入口，
它构建并执行 CMake 目标 `test_aclop_quant_batch_matmul_int8_experiment`。

示例复用 `experimental/common/examples/acl_op_runner.h` 和 `run_aclop_example.sh`。
公共文件由 #12317 先行交付；合入顺序为 #12317 → #12318 → #12301。
后续 PR 合入前同步已合入的公共文件，使最终差异仅保留各自算子内容。

示例使用全 1 INT8 矩阵及不同的行列缩放，按 BF16 位模式读回并与独立标量计算比较。
