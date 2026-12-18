# dynamic_block_quant

## 产品支持情况

<!-- npu="960" id7 -->

- <term>Ascend 960DT系列产品</term>：支持

<!-- end id7 -->

<!-- npu="950" id1 -->

- <term>Ascend 950PR&950DT系列产品</term>：支持

<!-- end id1 -->

<!-- npu="A3" id2 -->

- <term>Atlas A3系列产品</term>：不支持

<!-- end id2 -->

<!-- npu="910b" id3 -->

- <term>Atlas A2系列产品</term>：不支持

<!-- end id3 -->

<!-- npu="310b" id4 -->

- <term>Atlas 200I/500 A2推理产品</term>：不支持

<!-- end id4 -->

<!-- npu="310p" id5 -->

- <term>Atlas推理系列产品</term>：不支持

<!-- end id5 -->

<!-- npu="910" id6 -->

- <term>Atlas训练系列产品</term>：不支持

<!-- end id6 -->

## 功能说明

- 接口功能：以数据块（32\*32）为基本块对输入做MX量化。每个基本块计算一个量化参数scale，并广播为 -1轴（scale1）与 -2轴（scale2）两路E8M0输出；块内元素除以scale后按round_mode转换为dst_type，得到量化结果y。
- 计算公式：同[aclnnDynamicBlockMxQuant](./aclnnDynamicBlockMxQuant.md)与[aclnnDynamicBlockMxQuantV2](./aclnnDynamicBlockMxQuantV2.md)功能说明（scale_alg=0为OCP指数算法，scale_alg=1为cuBLAS ceil，scale_alg=2为Dynamic Dtype Range）。
- 接口版本：本torch扩展接口一个schema同时覆盖两套ACLNN接口——**不传`max_low_bound`** 时调用`aclnnDynamicBlockMxQuant`（V1，兼容旧版CANN）；**传入`max_low_bound`** 时调用`aclnnDynamicBlockMxQuantV2`。

## 函数原型

```python
cann_ops_nn.dynamic_block_quant(
    x,
    quant_mode=0,
    *,
    round_mode='rint',
    dst_type=296,
    scale_alg=0,
    dst_type_max=0.0,
    max_low_bound=None
) -> Tuple[Tensor, Tensor, Tensor]
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | 必选 | 待量化的输入数据。`dst_type`为FLOAT4时最后一维必须为偶数。 | float16、bfloat16、float32 | 2维或3维 |
| `quant_mode` | int | 可选 | 量化类型，当前仅支持0（DynamicBlockMxQuant，MX量化）。默认0。 | - | - |
| `round_mode` | str | 可选 | 元素转换舍入模式，支持`'rint'`/`'round'`/`'floor'`；`dst_type`为FP8时仅支持`'rint'`。默认`'rint'`。 | - | - |
| `dst_type` | int | 可选 | 输出y的数据类型（torch_npu dtype枚举）：291=FLOAT8_E5M2，292=FLOAT8_E4M3FN，296=FLOAT4_E2M1，297=FLOAT4_E1M2。默认`296`。 | - | - |
| `scale_alg` | int | 可选 | scale计算方法：0=OCP Microscaling Formats (Mx) Specification；1=cuBLAS ceil（仅FP8）；2=Dynamic Dtype Range（仅FLOAT4_E2M1）。默认`0`。 | - | - |
| `dst_type_max` | float | 可选 | 目标数据类型最大值`Amax(DType)`，仅`scale_alg=2`生效；取`0.0`（使用目标类型最大值）或`[6.0, 12.0]`。默认`0.0`。 | - | - |
| `max_low_bound` | float | 可选 | 块内最大绝对值的下界钳位值，仅`scale_alg=1`时允许传入，需为非负有限数；`Amax = max(Amax, max_low_bound)`，块内元素全为0时不钳位。**不传（默认None）走ACLNN V1，传入走ACLNN V2。** | - | - |

## 返回值说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `y` | Tensor | 必选 | 量化结果。FLOAT4输出以uint8承载（每字节2个元素，最后一维减半）；FP8输出与输入x同shape。 | float4_e2m1/float4_e1m2（uint8承载）、float8_e5m2、float8_e4m3fn | FLOAT4：`x.shape[:-1] + [N // 2]`；FP8：与x一致 |
| `scale1` | Tensor | 必选 | -1轴每个32元素块的量化scale，成对存放（末维固定为2）。 | float8_e8m0fnu | `(..., ceil(ceil(N / 32) / 2), 2)` |
| `scale2` | Tensor | 必选 | -2轴每个32元素块的量化scale，成对存放（末维固定为2）。 | float8_e8m0fnu | `(..., ceil(ceil(M / 32) / 2), N, 2)` |

## 约束说明

- 该接口支持推理场景下使用。
- 执行模式：支持eager（单算子直接调用）与TorchAir图模式调用（converter见`torch_extension/cann_ops_nn/ops/quant/dynamic_block_quant/graph_convert_dynamic_block_quant.py`）。
- `x`仅支持2维或3维；dtype支持float16/bfloat16/float32；`dst_type`为FLOAT4时最后一维必须为偶数；不支持空Tensor。
- `scale_alg=1`时`dst_type`必须为FLOAT8_E5M2/FLOAT8_E4M3FN；`scale_alg=2`时`dst_type`必须为FLOAT4_E2M1。
- `dst_type_max`需为有限值，且为`0.0`或`[6.0, 12.0]`；`scale_alg != 2`时必须为`0.0`。
- `max_low_bound`仅在`scale_alg=1`时允许传入；传入即走ACLNN V2接口。`max_low_bound=0.0`与不传的数值行为一致，但不传时走V1接口。

## 确定性计算

- 默认支持确定性计算。

## 调用示例

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  M, N = 128, 256
  x = torch.randn(M, N, dtype=torch.bfloat16).npu()

  # V1接口（不传max_low_bound）：OCP算法 + FLOAT4_E2M1输出
  y, scale1, scale2 = cann_ops_nn.dynamic_block_quant(x, dst_type=296, scale_alg=0)
  print(y.shape, scale1.shape, scale2.shape)  # torch.Size([128, 128]) torch.Size([128, 4, 2]) torch.Size([2, 256, 2])

  # V2接口（传max_low_bound）：cuBLAS ceil算法 + FP8输出 + 下界钳位
  y, scale1, scale2 = cann_ops_nn.dynamic_block_quant(
      x, dst_type=292, scale_alg=1, max_low_bound=0.5)
  print(y.shape, y.dtype)  # torch.Size([128, 256]) torch.float8_e4m3fn
  ```

- TorchAir图模式调用：

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn

  class Model(torch.nn.Module):
      def forward(self, x):
          return cann_ops_nn.dynamic_block_quant(
              x, dst_type=292, scale_alg=1, max_low_bound=0.5)

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=False)
  x = torch.randn(128, 256, dtype=torch.bfloat16).npu()
  y, scale1, scale2 = model(x)
  ```
