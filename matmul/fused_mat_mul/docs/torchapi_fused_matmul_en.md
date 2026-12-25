# fused_matmul

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:11:35.909Z pushedAt=2026-11-25T07:56:35.430Z nl=2 -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas training products</term>: Not supported
<!-- end id7 -->

## Function

- Description: fuses matrix multiplication with general vector computation. The underlying implementation encapsulates aclnnFusedMatmulV2.
- Formula:

  $$
  y = OP((x @ x2 + bias), x3)
  $$

  The computations supported by fused_op_type are as follows:

  - "": $y = x @ x2 + bias$.
  - "add": $y = (x @ x2 + bias) + x3$.
  - "mul": $y = (x @ x2 + bias) * x3$.
  - "gelu_erf": $y = gelu\_erf(x @ x2 + bias)$.
  - "gelu_tanh": $y = gelu\_tanh(x @ x2 + bias)$.
  - "relu": $y = relu(x @ x2 + bias)$.
  - "sigmoid": $y = sigmoid(x @ x2 + bias) = 1 / (1 + exp(-(x @ x2 + bias)))$.
  - "16cast32": $y = cast\_float32(x @ x2 + bias)$.

  When fused_op_type="add" and alpha or beta is not 1:

  $$
  y = alpha * (x @ x2) + beta * x3
  $$

  This use case does not support bias. The operator internally completes the computation in scale_add fusion mode.

## Prototype

```python
cann_ops_nn.fused_matmul(
    x,
    x2,
    *,
    bias=None,
    x3=None,
    alpha=None,
    beta=None,
    fused_op_type="",
) -> Tensor
```

## Parameters

| Parameter | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
| --- | --- | --- | --- | --- | --- |
| x | Tensor | Required | First input matrix of the matrix multiplication, with the last two dimensions (M, K). | torch.float16, torch.bfloat16, torch.float32 | Supports 2-8 dimensions when fused_op_type is "" or "relu" (2-6 on other products); 2-3 dimensions when it is "add" or "mul"; 2 dimensions for other values. |
| x2 | Tensor | Required | Second input matrix of the matrix multiplication, with the last two dimensions (K, N). The data type and the length of dimension K must be the same as those of x. | Same as x | Supports 2-8 dimensions when fused_op_type is "" or "relu" (2-6 on other products); 2-3 dimensions when it is "add" or "mul"; 2 dimensions for other values. |
| bias | Tensor | Optional | The bias of the matrix multiplication. It takes effect only when fused_op_type is "", "16cast32", "relu", "add", "mul", "gelu_erf", "gelu_tanh", or "sigmoid". | torch.float16, torch.bfloat16, torch.float32 | (N,) or (1, N), where N is the last dimension of the logical shape of x2. |
| x3 | Tensor | Optional | Input matrix of the fused operation. Required when fused_op_type is "add" or "mul"; must be None in other use cases. | Same as x | 2-3 dimensions |
| alpha | float | Optional | Scaling coefficient of the matrix multiplication result. Defaults to 1.0 when None is passed in; the value passed in is converted to FP32 internally by the API. | - | - |
| beta | float | Optional | Scaling coefficient of x3. Defaults to 1.0 when None is passed in; the value passed in is converted to FP32 internally by the API. | - | - |
| fused_op_type | str | Optional | The fusion mode. Supports "", "16cast32", "add", "mul", "gelu_erf", "gelu_tanh", "relu", and "sigmoid". The default value is "". "scale_add" is used internally by the operator and is not supported for user input. | - | - |

## Return Values

| Output | Output Type | Description | Data Type | Dimension (Shape) |
| --- | --- | --- | --- | --- |
| y | Tensor | Output of the fused matrix multiplication. | torch.float32 when fused_op_type is "16cast32", otherwise the same as x | (..., M, N) |

## Constraints

- For all fusion modes that support bias, the shape of bias must be (N,) or (1, N), where N is the last dimension of the logical shape of x2. The data type of bias must be consistent with the matrix input or be FLOAT32. When bias is passed in, the K axis of the matrix multiplication must be greater than 0.
- For GELU (gelu_erf, gelu_tanh) and Sigmoid (sigmoid), the computation order is to first perform matrix multiplication and add bias, then apply the activation element-wise. When bias is not passed in, no bias is added.
<!-- npu="960,950" id9 -->
- When fused_op_type="sigmoid", only Ascend 960DT products and Ascend 950PR&950DT products are supported. x, x2, and the output must be 2D. The data type must be torch.float16 for all or torch.bfloat16 for all. The shape of x is (M, K), the shape of x2 is (K, N), and the shape of the output is (M, N). M, N, and K must all be greater than 0. x3 must be None. alpha and beta can only be None or 1.
<!-- end id9 -->
<!-- npu="960,950" id10 -->
- When fused_op_type="mul", or when fused_op_type="add" and both alpha and beta are None or 1, only <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term> are supported.
<!-- end id10 -->
<!-- npu="A3,910b" id8 -->
- <term>Atlas A2 products</term> and <term>Atlas A3 products</term> only support ND input with fused_op_type="relu". The data type is float16, bfloat16, or float32. For float32, KEEP_DTYPE defaults to true FP32. When torch.npu.matmul.allow_hf32 is enabled, HF32 is used. The formula is y = relu(x @ x2 + bias).
<!-- end id8 -->

- This API currently supports calls in single-operator mode.
- x, x2, bias, and x3 must be NPU tensors. None can be passed in for optional tensors.
- The data types of x and x2 must be consistent, and their shapes must satisfy the matrix multiplication relationship. In multi-dimensional scenarios, the batch dimensions of x and x2 must be consistent. Batch axis broadcast is not supported, except for the following relu shared-x2 scenario.
- If a leading batch axis of x, x2, or x3 is produced by expand (the axis has stride 0 and a length greater than 1, that is, single-batch data expanded to multiple batches), the underlying implementation does not support this broadcast, while the aclnn API converts the input into a contiguous tensor through Contiguous before computation. When the batch count or matrix dimensions are large, this materialization takes extra memory and may cause OOM. Ensure that the data of each batch axis is stored independently.
<!-- npu="960,950" id11 -->
- <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>: When fused_op_type="relu", the scenario where x is 3-8 dimensions, x is not transposed, and all batch axes of x2 are 1 (including x2 being 2D) is supported. In this case, the number of dimensions of x and x2 can be different. The output shape is determined by the batch axis broadcast rule of MatMul. The product of all batch axes of x and the M axis length must not exceed INT32_MAX.
<!-- end id11 -->
- When x is torch.float16 or torch.bfloat16, the data type of bias must be the same as that of x or torch.float32. When x is torch.float32, bias must be torch.float32.
- When fused_op_type is "add" or "mul", the data type of x3 must be the same as that of x.
- When fused_op_type is "add" or "mul", in BMM (3D) use cases, x3 supports 2-3 dimensions. A 2D x3 can be broadcast as a matrix for a 3D output, and the batch axis of a 3D x3 must be the same as that of y or 1.
- When alpha or beta is not 1, only the 2D or 3D scenario with fused_op_type="add" is supported. bias and batch axis broadcast are not supported. x, x2, x3, and y must be of the same torch.float16, torch.bfloat16, or torch.float32 data type. For the float32 scenario, HF32 must be enabled (cube_math_type=USE_HF32 or allow_hf32=True).
- The string length of fused_op_type cannot exceed 100.
- torch_npu.npu.matmul.cube_math_type has the highest priority. If the value is not None, the API directly uses the Cube computation mode set by it, and torch.npu.matmul.allow_hf32 does not take effect. If the value is None, the API selects USE_HF32 or KEEP_DTYPE based on torch.npu.matmul.allow_hf32.

## Deterministic Computation

Deterministic computation is supported by default.

## Examples

- Single-operator mode call (eager)

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  x = torch.randn((32, 21, 9), dtype=torch.bfloat16).to("npu")
  x2 = torch.randn((32, 9, 16), dtype=torch.bfloat16).to("npu")
  x3 = torch.randn((32, 21, 16), dtype=torch.bfloat16).to("npu")

  y = cann_ops_nn.fused_matmul(
      x,
      x2,
      x3=x3,
      alpha=1.5,
      beta=0.5,
      fused_op_type="add",
  )
  print(y.shape, y.dtype)
  ```

- Sigmoid fusion call

  ```python
  import torch
  import torch_npu
  import cann_ops_nn

  x = torch.randn((32, 64), dtype=torch.bfloat16).to("npu")
  x2 = torch.randn((64, 128), dtype=torch.bfloat16).to("npu")
  bias = torch.randn((128,), dtype=torch.float32).to("npu")

  y = cann_ops_nn.fused_matmul(x, x2, bias=bias, fused_op_type="sigmoid")
  print(y.shape, y.dtype)
  ```
