# AddRmsNormHiF4Quant

English | [简体中文](./README.md)

## Applicable Products

| Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     ×    |
|  <term>Atlas A3 products</term>   |     ×    |
|  <term>Atlas A2 products</term>     |     ×    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |

## Function

- Operator function: a fused operator that combines Add + RmsNorm normalization + HiFloat4 (HiF4) three-level hierarchical scaling quantization. It first adds the two inputs, then applies RmsNorm normalization to the result, and finally performs block-wise HiF4 quantization on the normalized output, producing a HIFLOAT4 quantized tensor and the corresponding HIFLOAT4_SCALE scaling factors.

- Calculation formula:

  1. Add:
     $$
     x = x_1 + x_2
     $$

  2. RmsNorm normalization:
     $$
     y = \frac{x}{\operatorname{Rms}(\mathbf{x})} \cdot gamma + beta, \quad \text{where } \operatorname{Rms}(\mathbf{x}) = \sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2 + epsilon}
     $$

     Where $n$ is the number of elements on the normalization axis (trailing axis), and $x_i$ is the $i$th element of $x$ on the normalization axis.

  3. The RmsNorm output is divided into blocks of 64 elements (denoted as $V_{64}$) along the trailing axis, and the HiF4 quantization parameters are calculated independently for each block.

  **Step 1: Hierarchical maximum**

  $$
  V_{max16}[k] = \max_{j=0}^{3}|V_{64}[4k+j]|, \quad k = 0,1,\ldots,15 \quad \text{(maximum absolute value of every 4 adjacent elements, 16 values in total)}
  $$

  $$
  V_{max8}[m] = \max(V_{max16}[2m],\;V_{max16}[2m+1]), \quad m = 0,1,\ldots,7 \quad \text{(maximum of every 2 adjacent values, 8 values in total)}
  $$

  $$
  V_{max} = \max_{m=0}^{7}V_{max8}[m] \quad \text{(maximum absolute value of the whole block)}
  $$

  **Step 2: Level-1 scaling factor (Ea, E6M2 format, shared by 64 elements)**

  $$
  SF = V_{max} \times \frac{1}{7} \quad \text{(BF16 constant multiplication)}
  $$

  $$
  Ea = \text{Cast}_{fp8\_e6m2}(SF) \quad \text{(BF16→E6M2 format conversion)}
  $$

  $$
  SF_{rec} = \frac{1}{\operatorname{Decode}_{e6m2}(Ea)} \quad \text{(reciprocal of the E6M2 scaling factor, with the result in BF16)}
  $$

  The Eb/Ec comparison thresholds are selected by `scale_alg`, and the default value is 0:

  | scale_alg | Strategy | thd_Eb | thd_Ec |
  | :---: | :--- | :---: | :---: |
  | 0 | mse_first | 4 | 2 |
  | 1 | unbiased | 3.75 | 1.875 |

  **Step 3: Level-2 scaling factor (Eb, E1M0 format, shared by 8 elements)**

  $$
  Eb[m] = \begin{cases}1, & V_{max8}[m] \times SF_{rec} \geq thd_{Eb} \\ 0, & \text{otherwise}\end{cases}, \quad m = 0,1,\ldots,7
  $$

  **Step 4: Level-3 scaling factor (Ec, E1M0 format, shared by 4 elements)**

  $$
  Ec[k] = \begin{cases}1, & V_{max16}[k] \times SF_{rec} \times 2^{-Eb[\lfloor k/2 \rfloor]} \geq thd_{Ec} \\ 0, & \text{otherwise}\end{cases}, \quad k = 0,1,\ldots,15
  $$

  **Step 5: Quantization output (S1P2 format, overflow saturation)**

  $$
  V_{in} = V_{64} \times SF_{rec} \times 2^{-Eb} \times 2^{-Ec} \quad \text{(element-wise scaling)}
  $$

  $$
  yOut = \text{SatCast}_{fp4x2\_s1p2}(V_{in}) \quad \text{(BF16→S1P2 format conversion, overflow saturation)}
  $$

  **Output scale assembly**: the scale of each block is of type HIFLOAT4_SCALE, which is encoded by combining Ea (E6M2), Eb (8-bit packed), and Ec (16-bit packed), totaling 4 bytes (32 bits).

- Description of the three-level scaling factor formats:

  | Scaling Factor | Format | Width | Sharing Granularity |
  | :---: | :---: | :---: | :---: |
  | Ea (Block Scale) | E6M2 | 8-bit | Shared by 64 elements |
  | Eb (Sub-block Scale) | E1M0 | 1-bit | Shared by 8 elements |
  | Ec (Micro-block Scale) | E1M0 | 1-bit | Shared by 4 elements |

## Parameters

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 380px">
  <col style="width: 250px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data type</th>
      <th>Data format</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x1</td>
      <td>Input</td>
      <td>Device-side tensor, source data tensor 1 in the normalization process, corresponding to x1 in the formula. Non-contiguous tensors and empty tensors are supported.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Device-side tensor, source data tensor 2 in the normalization process, corresponding to x2 in the formula. The shape and data type must be the same as those of x1. Non-contiguous tensors and empty tensors are supported.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>Input</td>
      <td>Device-side tensor, weight tensor in the normalization process, corresponding to gamma in the formula. The shape is one-dimensional and must match the trailing axis of x1. Non-contiguous tensors and empty tensors are supported.</td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>Optional input</td>
      <td>Device-side tensor, bias term in the normalization process, corresponding to beta in the formula. This is an optional parameter and a null pointer can be passed in; if provided, the shape and data type must be the same as those of gamma. Non-contiguous tensors and empty tensors are supported.</td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>Optional attribute</td>
      <td>Value added to the denominator to ensure numerical stability. The default value is 1e-6.</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>output_rstd</td>
      <td>Optional attribute</td>
      <td>Whether to output a valid rstd. True and False are supported, and the default value is False. When it is False, rstd is an invalid placeholder output.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale_alg</td>
      <td>Optional attribute</td>
      <td>HiF4 Eb/Ec comparison threshold strategy. Only 0 and 1 are supported, and the default value is 0. The value 0 indicates mse_first, with thresholds of 4 and 2; the value 1 indicates unbiased, with thresholds of 3.75 and 1.875.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Device-side tensor, the normalized and HiF4-quantized result in S1P2 format. The shape is the same as that of x1. Empty tensors are supported.</td>
      <td>HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>Output</td>
      <td>Device-side tensor, the sum of x1 and x2. The shape and data type are the same as those of x1. Empty tensors are supported.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>Output</td>
      <td>Device-side tensor, the packed output of the three-level scaling factors. The shape is the shape of x1 with the trailing axis replaced by ceil(x1 trailing axis/64) and a trailing dimension of 1 appended, that is, the rank is 1 greater than that of x1. It stores the packed three-level scaling factors (4 bytes per block: Ea + Eb + Ec packed). Empty tensors are supported.</td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rstd</td>
      <td>Output</td>
      <td>Device-side tensor, the reciprocal of the standard deviation after normalization. When output_rstd is True, the shape is the same as the leading dimensions of the shape of x1 (the dimensions that do not need normalization), and the last dimension is 1. When output_rstd is False, rstd is an invalid placeholder output.</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## Constraints

- Inputs x1 and x2 of the ACLNN and GE graph modes support 1-7 dimensional tensors. Empty tensors are supported, and the shapes must be exactly the same.
- Inputs x1 and x2 of the PyTorch interface support 2-7 dimensional tensors.
- The value of the trailing axis of input x1 must be a multiple of 64.
- gamma must be one-dimensional, with an axis length equal to the trailing axis size of x1; its data type must be the same as that of x1 or be FLOAT32.
- beta (if provided) must have the same shape and data type as gamma, and its data type must be the same as that of x1 or be FLOAT32.
- The output y is in HIFLOAT4 format (S1P2), with every two 4-bit elements packed into one byte. In ACLNN and GE graph modes, its logical shape is the same as that of x1; in the PyTorch API, it is returned as uint8 with the trailing axis length equal to half that of x1.
- The output scale is in HIFLOAT4_SCALE format, with rank(scale) = rank(x1) + 1, shape[-2] = ceil(x1.shape[-1] / 64), shape[-1] = 1, and the other dimensions the same as those of x1.
- In empty tensor scenarios, if only the trailing axis of x1 has length 0 and output_rstd is True, the output elements of rstd are NaN.

## Invocation Description

| Invocation method | Sample code | Description |
| :--- | :--- | :--- |
| aclnn API | [test_aclnn_add_rms_norm_hi_f4_quant](examples/arch92/test_aclnn_add_rms_norm_hi_f4_quant.cpp) | Invoke the AddRmsNormHiF4Quant operator through the [aclnnAddRmsNormHiF4Quant](docs/aclnnAddRmsNormHiF4Quant_en.md) interface. |
| GE graph mode | - | Invoke the AddRmsNormHiF4Quant operator by constructing a graph through the [operator IR](op_graph/add_rms_norm_hi_f4_quant_proto.h). |
| PyTorch API | - | Invoke the AddRmsNormHiF4Quant operator through the [cann_ops_nn.add_rms_norm_hi_f4_quant](docs/torchapi_add_rms_norm_hi_f4_quant_en.md) interface. |
