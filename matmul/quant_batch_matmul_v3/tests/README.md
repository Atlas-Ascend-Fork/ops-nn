# QuantBatchMatmulV3 测试

覆盖 INT8/INT4 整数量化、FP8/HIF8 PerBlock、MXFP8/MXFP4、PerToken、doubleScale 等量化通路，以及 WeightNZ / ScaleNZ 布局。算子规格见 [README](../README.md)。

| 目录 | 测试内容 |
| --- | --- |
| [ut/op_api](ut/op_api) | ACLNN V3 / V4 / WeightNz 的接口参数与边界校验 |
| [ut/op_host](ut/op_host) | InferShape 与 Tiling（arch22 / arch35 / arch92、pergroup、pertile） |
| [ut/op_kernel](ut/op_kernel) | CSV 驱动的 Kernel UT，含 arch35 独立模板用例 |
| [ut/op_graph](ut/op_graph) | 图 pass：fallback、transpose fusion、ZZMatMul→QBMMV3、format 选择、InferShape |
| [ut/framework](ut/framework) | ONNX 插件 |
| [st/arch35](st/arch35) | TTK Kernel、ACLNN、E2E 用例 |
| [st/aclnnQuantMatmulV3](st/aclnnQuantMatmulV3)、[V4](st/aclnnQuantMatmulV4)、[WeightNz](st/aclnnQuantMatmulWeightNz) | ATK executor 资产（`atk_*.json` + `executor_*.py`），由 ATK 框架加载，不在本仓 CI 内 |
| [st/test_scalenz_input_contract.py](st/test_scalenz_input_contract.py) | WeightNZ + ScaleNZ 的 NPU 系统测试 |
| [assets/spec.py](assets/spec.py) | Kernel / ACLNN / E2E 三条通路的 Golden 与精度比较 |

## 环境准备

- Linux + Ascend 950（ST 用例位于 `arch35`，对应 `ascend950`），配置配套的 CANN 与 ops-tensor/Blaze，并安装当前版本的 Host/API 与 Kernel 算子包，参见[编译安装说明](../../../docs/zh/install/build.md)。Kernel UT 还需要 tikicpulib。
- TTK 的 Golden 依赖 `torch`、`ml-dtypes`、`en-dtypes>=0.0.4`（`assets/spec.py` 在模块级导入）。E2E 调用 `torch_npu.npu_quant_matmul`，还需要 `torch_npu`。
- WeightNZ + ScaleNZ 的系统测试额外需要 `torch_npu` 与构建出的自定义 ACLNN 动态库。

## UT

在 ops-nn 根目录执行：

```bash
pip3 install -r tests/requirements.txt

bash build.sh -u --opapi    --ops=quant_batch_matmul_v3 --soc=ascend950
bash build.sh -u --ophost   --ops=quant_batch_matmul_v3 --soc=ascend950
bash build.sh -u --opkernel --ops=quant_batch_matmul_v3 --soc=ascend950
bash build.sh -u --opgraph  --ops=quant_batch_matmul_v3 --soc=ascend950
```

Kernel UT 用例见 [CSV](ut/op_kernel/test_quant_batch_matmul_v3.csv)。`socVersion` 与 `prefix` 决定加载哪组模板实例（CSV 同时含 `Ascend910B2` 与 `Dav3510` 行）；`result` 表示期望 tiling 是否成功，`tilingData` 是传给 Kernel 的 tiling 数据，修改用例参数时需同步更新这两列。arch35 另有两份独立模板用例，见 [arch35](ut/op_kernel/arch35)。

## TTK ST

| 测试入口 | 子命令 | 用例文件 |
| --- | --- | --- |
| Kernel | `kernel` | [ttk_kernel_quant_batch_matmul_v3_st.csv](st/arch35/ttk_kernel_quant_batch_matmul_v3_st.csv)（29 例） |
| ACLNN | `aclnn` | [ttk_aclnn_quant_batch_matmul_v3_basic_st.csv](st/arch35/ttk_aclnn_quant_batch_matmul_v3_basic_st.csv)（8 例） |
| E2E | `e2e` | [ttk_e2e_quant_batch_matmul_v3_basic_st.csv](st/arch35/ttk_e2e_quant_batch_matmul_v3_basic_st.csv)（8 例） |

在 ops-test-kit 目录运行，例如 Kernel：

```bash
cd /path/to/ops-test-kit
OP_TESTS=/path/to/ops-nn/matmul/quant_batch_matmul_v3/tests
python3 -m ttk kernel \
  -i "$OP_TESTS/st/arch35/ttk_kernel_quant_batch_matmul_v3_st.csv" \
  --plugin "$OP_TESTS/assets/spec.py" -b=release -d=false \
  --pc=16 --run 1 --task-prof false --no-memory-check
```

其他入口替换子命令与 CSV：

```bash
python3 -m ttk aclnn \
  -i "$OP_TESTS/st/arch35/ttk_aclnn_quant_batch_matmul_v3_basic_st.csv" \
  --plugin "$OP_TESTS/assets/spec.py" \
  --pc=16 --run 1 --task-prof false --no-memory-check

python3 -m ttk e2e \
  -i "$OP_TESTS/st/arch35/ttk_e2e_quant_batch_matmul_v3_basic_st.csv" \
  --plugin "$OP_TESTS/assets/spec.py" \
  --pc=16 --run 1 --task-prof false --no-memory-check
```

- `-b=release` 复用已安装算子包中的预编译 Kernel。算子包与用例版本不一致会报 `BINARY_MATCH_FAILURE`，需重新编译并安装当前版本的算子包。
- `-d=false` 关闭动态 shape 变体，只跑用例声明的静态形状。
- `--pc=16`、`--run 1`、`--task-prof false`、`--no-memory-check` 与 CI 一致。CI 另外传入 `--compare close`，使用同一个 TestSpec 比较函数。
- CPU Golden 在 `assets/spec.py` 中实现，结果 CSV 的 `precision_status` 应为 `PASS`。
- 复跑单个用例时加 `-t <testcase_name>`，例如 `-t qbmm_BB_case0001`。
- CI 不指定 `--seed`。需要复现某次运行时，记录并使用当次的 `--seed`；不同 seed 生成不同输入，结论可能不同。

### 用例配置

- Kernel：`input_shapes` 填物理形状，`input_ori_shapes` 填逻辑形状；`input_formats` / `input_ori_formats` 描述 NZ（`FRACTAL_NZ`）。`attributes` 中：
  - `dtype` 是输出 dtype 的 CANN 枚举（如 `1` 为 DT_FLOAT16），与 `output_dtypes` 对应；
  - `transpose_x1` / `transpose_x2` 为转置标记；
  - `group_size` 按 `(gsM << 32) | (gsN << 16) | gsK` 编码，例如 `549764202624` 为 `128/128/128`，`4295032864` 为 `1/1/32`。
- ACLNN：`tensor_view_shapes` 填逻辑形状，`output_tensor_indexes` 指向 `out`；输出 dtype 由 `out` tensor 的 dtype 决定，没有独立属性。属性名为 `transposeX1` / `transposeX2` / `groupSize`。
- E2E：`api_name` 为 `torch_npu.npu_quant_matmul`，tensor 顺序为 `x1,x2,scale,offset,pertoken_scale,bias`。`output_dtype`、`scale_dtype`、`pertoken_scale_dtype` 使用 torch ScalarType（`1`=int8、`3`=int32、`5`=float16、`6`=float32、`15`=bfloat16），不是 CANN 枚举。FP4 场景使用 `uint8` 载体，并设置 `x1_dtype=x2_dtype=296`。
- uint64 scale：低 32 位是 deq scale（仅高 19 bit 有效）；int8 输出还需把 9 bit offset 放在 bit37 起，并置 bit46。`customize_inputs` 会重新生成合理化取值，避免随机输入落入非法编码。
- WeightNZ / ScaleNZ：MX 的 scale 在 Kernel 用例中以 `FRACTAL_NZ` 描述，存储形状为 `(..., N1, Kg, 16, 2)`、逻辑形状以 `(Kg, N, 2)` 结尾，`assets/spec.py` 负责解包（`scale_nz_to_nd` / `aclnn_mx_nz_to_nd`）。
- `assets/spec.py` 的 `__spec__` 注册了 6 个入口，分别是 `quant_batch_matmul_v3`（Kernel）、`aclnnQuantMatmulV3`、`aclnnQuantMatmulV4`、`aclnnQuantMatmulV5`、`aclnnQuantMatmulWeightNz` 和 `torch_npu.npu_quant_matmul`。新增 API 时在此注册对应 TestSpec 类。

## NPU 系统测试（WeightNZ + ScaleNZ）

[test_scalenz_input_contract.py](st/test_scalenz_input_contract.py) 覆盖 WeightNZ 与 ScaleNZ 在 eager、直接 ACLNN、ACLNN Graph 三条链路上的输入契约；[test_scalenz_failure_propagation.py](st/test_scalenz_failure_propagation.py) 校验非法输入的拒绝路径；[scalenz_test_utils.py](st/scalenz_test_utils.py) 提供错误分类。

每个进程只跑一条链路：

```bash
cd matmul/quant_batch_matmul_v3/tests/st
QBMM_CUSTOM_OPAPI=/path/to/libcustom_opapi.so \
python3 test_scalenz_input_contract.py --mode direct --smoke
```

- `--mode {eager,direct,aclnn_graph}`：`eager` 走 torch 前端，`direct` / `aclnn_graph` 直接调 ACLNN。
- `QBMM_CUSTOM_OPAPI`：构建出的自定义 ACLNN 动态库；设置后会校验 API 解析到该库。
- `QBMM_DESCRIPTOR_PROBE`：按该算子包的 opdev 头文件与库编译的 `scalenz_descriptor_snapshot.cpp`，用于描述符不可变性检查；`direct` / `aclnn_graph` 缺少该探针会报错。
- `QBMM_TEST_OP_PLUGIN`：需要额外加载 torch 算子插件时使用。
- `QBMM_TEST_OUTPUT_DTYPE`：`fp32`（默认）/`fp16`/`bf16`，复用同一组接口用例。

## 精度判定

- CPU Golden 计算期望值，`TestSpec.compare` 负责验收。浮点输出的相对容差和超差元素比例上限均为 `0.001`，整数输出要求逐元素相等。
- 绝对容差使用 CSV 中的 `absolute_precision`，缺省值为 `1e-8`。省略 `--compare` 时，TestSpec 为浮点输出选择 `isclose`，沿用 CI 的 Golden 输入精度。
- Kernel 按输出 dtype 分支：`int32` 不参与 scale；`int8` 走 requant（含 offset）；浮点输出按 PerTensor / PerChannel / PerBlock / MX 各自的 scale 计算。分支由 `determine_quant_mode` 依据 scale dtype、维度、`group_size` 与 transpose 判定。
- ACLNN 与 E2E 复用同一份 Kernel Golden，只做接口参数映射与 NZ→ND 转换，因此三条通路的数值口径一致。
