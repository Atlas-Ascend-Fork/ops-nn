# InplaceApplyAddSign 测试

覆盖 `m_out` / `var_out` 乘加融合（单次舍入）在**相消点**（`|var_out|` 或 `|m_out|` 接近 0）上的逐位正确性。算子规格见 [README](../README.md)。

| 目录 | 测试内容 |
| --- | --- |
| [ut/op_host](ut/op_host) | InferShape 与 Tiling |
| [st/arch35/generate_cancel_cases.py](st/arch35/generate_cancel_cases.py) | 相消点 KERNEL 通路 ST 用例生成脚本（显式数值输入，固定种子） |
| [assets/golden.py](assets/golden.py) | KERNEL 通路的 golden：单次舍入参考模型 + `binary_equal` |

## 背景

算子公式：

```text
m_out   = beta * m + (1 - beta) * grad
var_out = var - lr * (alpha + sign_decay * sign(grad) * sign(m_out)) * grad
```

float32 下 `m_out` 与 `var_out` 中的乘加采用单次舍入（乘加融合）。在相消点上，"两个乘积各自舍入再相加 / 相减"与"单次舍入"的结果会差到末位甚至符号：

- `var ≈ (lr * u) * grad` 时，逐步舍入的 `var_out` 丢失乘积的舍入残差，相对误差被放大（本页用例中最高达 100%）；
- `beta * m ≈ -(1 - beta) * grad` 时，逐步舍入的 `m_out` 可能为 0 或取到相反符号，并经 `sign(m_out)` 传入 `var_out`。

通用容差（如混合容差）分辨不出这类差异，因此这组用例的 golden 是数学定义的**单次舍入逐位模型**，并以 `binary_equal` 逐位判定：实现一旦退回逐步舍入，下表中"有判定力"的用例即 FAIL。

## 生成用例

用例的输入是显式数值，运行前先生成（`.npy` 与 CSV 落在 `st/arch35/data/`，已被 `.gitignore` 忽略，不入库）：

```bash
cd /path/to/ops-nn
python3 optim/inplace_apply_add_sign/tests/st/arch35/generate_cancel_cases.py
```

- 随机量由固定种子生成，重复运行产物逐字节相同。
- 生成脚本会自检"问题单相消点元素"的期望值位型，不一致时直接报错退出。

## 运行

在 ops-test-kit 目录执行（需先安装当前版本的算子包，参见[编译安装说明](../../../docs/zh/install/build.md)）：

```bash
cd /path/to/ops-test-kit
OP_TESTS=/path/to/ops-nn/optim/inplace_apply_add_sign/tests
python3 -m ttk kernel \
  -i "$OP_TESTS/st/arch35/data/ttk_kernel_inplace_apply_add_sign_st.csv" \
  --plugin "$OP_TESTS/assets/golden.py" \
  --pc=1 --run 1 --task-prof false --warmup false --seed 42 --no-memory-check
```

- 不传 `--compare`：`assets/golden.py` 已为 float32 / float16 / bfloat16 声明 `binary_equal`。
- 复跑单个用例时加 `-t <testcase_name>`，例如 `-t ias_f32_cancel_var_issue_point`。
- 只校验 CSV 时加 `--validate`（不访问设备）。

## 预期结果

| 算子实现 | 结果 |
| --- | --- |
| 乘加融合（单次舍入，当前实现） | 9 / 9 PASS |
| 逐步舍入（两个乘积各自舍入再相加 / 相减） | 2 / 9 PASS、7 FAIL（FAIL 的恰为下表中"有判定力"的 7 条） |

## 用例

| 用例名 | dtype | 元素数 | 构造 | 修复前后判定力 |
| --- | --- | ---: | --- | --- |
| `ias_f32_cancel_var_issue_point` | float32 | 1024 | 问题单同款标量（lr=−10、alpha=10、sign_decay=−2⁻¹⁵、beta=0）下的普通取值域随机输入，固定下标 512 放入问题单的相消点元素（var=97.61474609375、grad=−0.9761465191841125） | 有 |
| `ias_f32_cancel_var_exact_product` | float32 | 1000 | `var = -fl32(c*grad)`，逐步舍入时 `var_out` 恒为 0 | 有 |
| `ias_f32_cancel_var_typical_scalars` | float32 | 1000 | 常见标量（`u`、`lr*u` 有舍入）下的 `var_out` 相消点及其 ±1 ulp 邻居 | 有 |
| `ias_f32_cancel_m_sign_sweep` | float32 | 1000 | `beta*m ≈ -(1-beta)*grad` 的扫掠，`m_out` 为非零微小量 | 有 |
| `ias_f32_random_general_multi_block` | float32 | 2000 | 普通取值域、大更新量标量；2 个 block，尾 block 的尾 tile 走 mask | 有 |
| `ias_f16_cancel_var_large_update` | float16 | 1000 | fp16 同路径（`mOut == mIn` 同址分支）+ RNE 回舍入 | 有 |
| `ias_f16_random_general` | float16 | 1024 | fp16 同路径，普通取值域 | 无（路径看护） |
| `ias_bf16_cancel_var_large_update` | bfloat16 | 1000 | bf16 同路径（`mOut == mIn` 同址分支）+ RNE 回舍入 | 有 |
| `ias_bf16_random_general` | bfloat16 | 1024 | bf16 同路径，普通取值域 | 无（路径看护） |

说明：

- fp16 / bf16 输入先精确提升到 float32 计算，结果按 RNE 回舍入。`beta*m` 在 float32 域精确，`m_out` 的融合在数学上不改变半精度结果；半精度用例的判定力只来自 `var_out` 一侧（乘积舍入残差在回舍入后仍保留的元素）。
- 两条"路径看护"用例在修复前后都 PASS，保留它们是为了看护 `mOut == mIn` 同址分支在普通数据上的逐位正确性（分支、掩码或别名处理出错时会 FAIL），不用于发现单次舍入的回退。
- 元素数为 1000 的用例不满整 tile，尾部走掩码路径；半精度用例对齐后含填充元素。
- 标量输入 `lr` / `alpha` / `sign_decay` / `beta` 在 `ias_f32_cancel_var_issue_point` 中混合使用 rank=0 与 `(1,)` 两种形态，其余用例为 `(1,)`。

## 修复前后误差对比

在 Ascend 950 上，分别用乘加融合（修复后）与逐步舍入（修复前）的算子包执行同一组用例，NPU 输出与期望值（单次舍入模型）离线逐元素比较。修复后 9 条用例的两个输出与期望值**逐位相同**（不同元素数、最大绝对误差、最大相对误差均为 0）；修复前如下（`c = fl32(-lr * u)`）：

| 用例 | 输出 | 不同元素数 | 最大绝对误差 | 最大相对误差 |
| --- | --- | ---: | ---: | ---: |
| `ias_f32_cancel_var_issue_point` | var_out | 111 / 1024 | 6.10352e-05 | 7.58e-03 |
| `ias_f32_cancel_var_exact_product` | var_out | 991 / 1000 | 3.80841e-06 | 1 |
| `ias_f32_cancel_var_typical_scalars` | var_out | 989 / 1000 | 4.53058e-13 | 1 |
| `ias_f32_cancel_var_typical_scalars` | m_out | 289 / 1000 | 5.96046e-08 | 1.82e-05 |
| `ias_f32_cancel_m_sign_sweep` | var_out | 112 / 1000 | 5.5481e-02 | 2.48e-03 |
| `ias_f32_cancel_m_sign_sweep` | m_out | 1000 / 1000 | 6.97947e-09 | 1 |
| `ias_f32_random_general_multi_block` | var_out | 218 / 2000 | 6.10352e-05 | 3.69e-05 |
| `ias_f16_cancel_var_large_update` | var_out | 268 / 1000 | 1.52588e-05 | 1.82e-02 |
| `ias_bf16_cancel_var_large_update` | var_out | 15 / 1000 | 4.88281e-04 | 7.75e-03 |

最大相对误差 = max(|输出 − 期望| / |期望|)，只在期望值 ≠ 0 的元素上统计；未列出的输出不同元素数为 0。相对误差为 1 的元素即"修复前输出恰为 0、期望为非零残差"的精确相消点。

问题单的相消点元素（`ias_f32_cancel_var_issue_point` 下标 512，var=97.61474609375、grad=−0.9761465191841125、lr=−10、alpha=10、sign_decay=−2⁻¹⁵、beta=0）：

| 来源 | var_out | 相对期望的误差 |
| --- | --- | ---: |
| 期望（单次舍入模型） | 0.000392071612 | — |
| 修复后 NPU | 0.000392071612 | 0 |
| 修复前 NPU | 0.000389099121 | 0.758% |
