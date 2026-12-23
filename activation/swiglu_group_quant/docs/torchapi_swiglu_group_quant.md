# swiglu_group_quant

## 产品支持情况

<!-- npu="960" id1 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id7 -->

## 功能说明

- 接口功能：

  对`x`执行SwiGLU后进行分组量化，支持Block FP8、MX、HIFLOAT8静态和动态量化、HIFLOAT4以及MX V2。单算子模式下，`scale_alg=1`时两种分组格式都调用`aclnnSwigluGroupQuantV4`。`scale_alg=0`时，二元组格式调用V3，MX V2调用V2，其余情况调用V1。

- 计算流程：

  1. 将`x`的最后一维均分为`A`、`B`两部分，计算SwiGLU结果；当`quant_mode=5`时使用`A * sigmoid(alpha * A) * (B + bias)`。
  2. 当`weight`非空时，对SwiGLU结果逐token乘以`weight`，得到量化输入。
  3. 按`quant_mode`对加权后的结果量化，输出`y`和`y_scale`。
  4. 当`output_origin=True`时，额外返回weight加权前的SwiGLU结果`y_origin`；否则返回shape为`[0]`的占位Tensor。

## 函数原型

```python
cann_ops_nn.swiglu_group_quant(
    x,
    weight=None,
    group_index=None,
    scale=None,
    *,
    dst_type=291,
    quant_mode=0,
    block_size=0,
    round_scale=False,
    clamp_limit=-1.0,
    dst_type_max=15.0,
    output_origin=False,
    alpha=1.0,
    bias=0.0,
    group_list_type=1,
    scale_alg=0,
) -> (Tensor, Tensor, Tensor)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度（shape） |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | 必选 | SwiGLU输入，最后一维会被均分为两部分。quant_mode=5仅支持2维；其他模式为2-8维（quant_mode为1或4时为2-7维）。 | `torch.float16`、`torch.bfloat16`（quant_mode为2/3时额外支持`torch.float32`） | 2-8维 |
| `weight` | Tensor | 可选 | 逐token权重，非空时乘到SwiGLU结果上，加权后的结果用于量化。元素个数等于`x`除最后一维外各维度的乘积。 | quant_mode=5支持`torch.float16`、`torch.bfloat16`、`torch.float32`，其他模式仅支持`torch.float32` | 1-8维 |
| `group_index` | Tensor | 可选 | 每组的token数。二元组格式只读取第二列count。shape为`[G]`或`[E, 2]`。 | `torch.int64` | 1或2维 |
| `scale` | Tensor | 可选（`quant_mode=2`时必选） | HIFLOAT8静态量化使用的scale，仅`quant_mode=2`时使用。 | `torch.float32` | 1维 |
| `dst_type` | int | 可选 | 目标量化类型的torch dtype编码，默认`291`。 | - | - |
| `quant_mode` | int | 可选 | 量化模式，支持`0`、`1`、`2`、`3`、`4`、`5`。其中`1`为原MX公式，`5`为MX V2公式。 | - | - |
| `block_size` | int | 可选 | 量化块大小，`0`表示使用模式默认值。 | - | - |
| `round_scale` | bool | 可选 | MX量化是否将scale舍入为2的幂，默认`False`；`quant_mode=1/5`时必须为`True`。 | - | - |
| `clamp_limit` | float | 可选 | SwiGLU计算前的截断阈值，默认`-1.0`表示不启用截断。 | - | - |
| `dst_type_max` | float | 可选 | HIFLOAT8动态量化计算scale时使用的最大有限值，默认`15.0`，须为正有限值；仅`quant_mode=3`生效。 | - | - |
| `output_origin` | bool | 可选 | 是否返回weight加权前的SwiGLU结果，默认`False`。 | - | - |
| `alpha` | float | 可选 | Sigmoid输入的缩放系数，默认值为`1.0`。<ul><li>mode 5要求有限正数。</li><li>mode 0/1/4必须使用1.0；mode 2/3不使用该参数。</li></ul> | - | - |
| `bias` | float | 可选 | SwiGLU第二分支的加法偏置，默认值为`0.0`。<ul><li>mode 5要求有限数。</li><li>mode 0/1/4必须使用0.0；mode 2/3不使用该参数。</li></ul> | - | - |
| `group_list_type` | int | 可选 | `1`（默认）使用一维count列表`[G]`。`2`要求传入`[E, 2]`的`[group_id, count]`二元组。 | - | - |
| `scale_alg` | int | 可选 | HIFLOAT4（`quant_mode=4`）量化时二级、三级scale减半阈值的算法选择。`0`（默认）为mse_first（有偏），阈值为4和2，MSE更优，建议PTQ推理场景使用；`1`为unbiased（无偏），阈值为3.75和1.875，建议训练场景使用。`quant_mode`不为4时必须为`0`，否则抛出异常。 | - | - |

### quant_mode与dst_type

| `quant_mode` | 含义 | `dst_type`支持值 | `y`的torch dtype | `y_scale`的torch dtype |
| --- | --- | --- | --- | --- |
| `0` | Block FP8 | `23`/`291`表示`float8_e5m2`；`24`/`292`表示`float8_e4m3fn` | `torch.float8_e5m2`或`torch.float8_e4m3fn` | `torch.float32` |
| `1` | MX FP8 | `23`、`24`、`291`、`292` | `torch.float8_e5m2`或`torch.float8_e4m3fn` | `torch.float8_e8m0fnu` |
| `2` | HIFLOAT8静态量化 | `290`表示HIFLOAT8 | `torch.uint8` | `torch.float32`，shape为`[0]` |
| `3` | HIFLOAT8动态量化 |  `290`表示HIFLOAT8 | `torch.uint8` | `torch.float32` |
| `4` | HIFLOAT4 | 不生效 | `torch.uint8`，每字节存两个值 | `torch.float32`，存放scale原始字节 |
| `5` | MX V2 FP8 | `23`、`24`、`291`、`292` | `torch.float8_e5m2`或`torch.float8_e4m3fn` | `torch.float8_e8m0fnu` |

#### dst_type编码说明

| `dst_type` | 对应类型 | 来源 | 下发到GE/ACL的类型 | 适用`quant_mode` |
| --- | --- | --- | --- | --- |
| `23` | `torch.float8_e5m2` | PyTorch原生dtype int值 | `DT_FLOAT8_E5M2` / `ACL_FLOAT8_E5M2` | `0`、`1`、`5` |
| `24` | `torch.float8_e4m3fn` | PyTorch原生dtype int值 | `DT_FLOAT8_E4M3FN` / `ACL_FLOAT8_E4M3FN` | `0`、`1`、`5` |
| `291` | `torch_npu.float8_e5m2`，语义同`torch.float8_e5m2` | torch_npu扩展dtype编码 | `DT_FLOAT8_E5M2` / `ACL_FLOAT8_E5M2` | `0`、`1`、`5` |
| `292` | `torch_npu.float8_e4m3fn`，语义同`torch.float8_e4m3fn` | torch_npu扩展dtype编码 | `DT_FLOAT8_E4M3FN` / `ACL_FLOAT8_E4M3FN` | `0`、`1`、`5` |
| `290` | `torch_npu.hifloat8` | torch_npu扩展dtype编码 | `DT_HIFLOAT8` / `ACL_HIFLOAT8` | `2`、`3` |

说明：`quant_mode=2/3`为HIFLOAT8模式，实际下发为`DT_HIFLOAT8`/`ACL_HIFLOAT8`。graph_convert会把上表中的torch dtype编码转换为GE dtype attr，ACLNN路径会把对应编码转换为`aclDataType`后调用底层接口。

## 返回值说明

| 参数名 | 参数类型 | 描述 | 数据类型 | 维度（shape） |
| --- | --- | --- | --- | --- |
| `y` | Tensor | 量化输出。HIFLOAT4的shape为`x.shape[:-1] + [D/4]`，FP8和HIFLOAT8为`x.shape[:-1] + [D/2]`。 | 参见“quant_mode与dst_type”章节 | 2-8维 |
| `y_scale` | Tensor | 量化scale输出。`quant_mode=0`时shape为`x.shape[:-1] + [ceil((D/2)/128)]`；`quant_mode=1/5`为`x.shape[:-1] + [ceil(ceil((D/2)/32)/2), 2]`；`quant_mode=2`为`[0]`；`quant_mode=3`为`[group_index.shape[0]]`或`[1]`，`quant_mode=4`为`x.shape[:-1] + [D/128, 1]`。 | 参见“quant_mode与dst_type”章节 | 1-8维 |
| `y_origin` | Tensor | weight加权前的SwiGLU结果或占位Tensor。`output_origin=True`时shape为`x.shape[:-1] + [D/2]`，否则为`[0]`。 | 与`x`相同 | 1-8维 |

其中`D = x.shape[-1]`。

## 约束说明

- 该接口支持单算子模式和TorchAir图模式调用。
- `x`、`weight`、`group_index`、`scale`均需为NPU Tensor；可选Tensor可以传`None`。
- `x`在模式5下为二维，在模式1和4下为2到7维，其他模式下为2到8维。对非空输入，模式0和4要求`D`为256的正整数倍，模式1和5要求`D`为64的正整数倍，模式2和3要求`D`为正偶数。
- `dst_type`支持FP8和HIFLOAT8对应的torch dtype编码，HIFLOAT4模式下可保留默认值，详见“dst_type编码说明”章节。
- `quant_mode=0`时仅支持FP8输出，`dst_type`支持`23`、`24`、`291`、`292`，`block_size`支持`0`或`128`。
- `quant_mode=1`时支持FP8输出，`dst_type`支持`23`、`24`、`291`、`292`，`block_size`支持`0`或`32`，`round_scale`必须为`True`。
- `quant_mode=5`时使用MX V2量化公式，仅支持FP8输出；`block_size`支持`0`或`32`，`round_scale`必须为`True`，要求`group_list_type=1`且`group_index`和`scale`为`None`。
- `quant_mode=2`时支持HIFLOAT8静态量化输出，需传入`scale`，`dst_type`、`block_size`和`round_scale`不生效，实际下发HIFLOAT8。
- `quant_mode=3`时支持HIFLOAT8动态量化输出，不使用`scale`，`dst_type`、`block_size`和`round_scale`不生效，实际下发HIFLOAT8。
<!-- npu="960" id8 -->
- <term>Ascend 960DT系列产品</term>：`quant_mode=4`需要支持HIFLOAT4的算子包，`dst_type`、`block_size`和`round_scale`不生效。每64个输出值对应4字节scale，使用`y_scale.view(torch.uint8)`可查看原始字节。图模式还要求TorchAir支持HIFLOAT4和HIFLOAT4_SCALE类型。
<!-- end id8 -->
- `quant_mode=3`时，每组输出一个scale，按`group_index`的行顺序排列。未传`group_index`时，`y_scale`的shape为`[1]`。
- `clamp_limit`不启用时使用默认占位值`-1.0`；启用时必须大于0。`quant_mode=5`时还必须为有限值。
- 所有支持的`quant_mode`均可通过`output_origin=True`输出weight加权前的`y_origin`。
- `group_index`中的count须大于等于0。`group_id`不参与计算。
- `quant_mode`为0、1或4时，`x`支持空Tensor。`quant_mode=5`时，仅当`x.shape[0]=0`且`D`为64的正整数倍时，`x`支持空Tensor。`quant_mode`为2或3时不支持空输入Tensor。仅当token数为0时，`weight`支持空Tensor。传入的`group_index`不得为空Tensor。
- 输入`x`和`weight`支持非连续Tensor。单算子模式下，`group_list_type=2`的`group_index`也支持非连续Tensor。`group_list_type=1`的`group_index`和`scale`须连续。

## 确定性计算

默认支持确定性计算。

## 调用说明

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_nn.ops

  # 单算子模式调用: Block FP8量化示例
  # x: [8, 512] float16 NPU Tensor, 最后一维512将被均分为两部分(每部分256)
  x = torch.randn(8, 512, dtype=torch.float16).npu()
  # dst_type=291: torch_npu.float8_e5m2; block_size=128: Block FP8量化块大小
  # 返回三元组: y为量化输出[8, 256]; y_scale为float32量化scale; y_origin为占位Tensor(output_origin=False时为空)
  y, y_scale, y_origin = torch.ops.cann_ops_nn.swiglu_group_quant(
      x,
      dst_type=291,
      quant_mode=0,
      block_size=128,
  )
  ```

- 图模式（TorchAir）调用：

  ```python
  import torch
  import torch_npu
  import torchair
  import cann_ops_nn.ops

  # 图模式(torchair)调用: 与单算子模式等价的Block FP8量化, 经torch.compile整图编译执行
  class Model(torch.nn.Module):
      def forward(self, x):
          y, y_scale, _ = torch.ops.cann_ops_nn.swiglu_group_quant(
              x,
              dst_type=291,
              quant_mode=0,
              block_size=128,
          )
          return y, y_scale

  model = torch.compile(Model().npu(), backend=torchair.get_npu_backend(), dynamic=False)
  x = torch.randn(8, 512, dtype=torch.float16).npu()
  y, y_scale = model(x)
  ```
