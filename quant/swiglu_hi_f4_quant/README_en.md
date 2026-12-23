# SwigluHiF4Quant

## Applicable Products

| Product                                                      | Supported |
| :----------------------------------------------------------- | :-------: |
| <term>Ascend 960DT products</term>                    |     √     |
| <term>Ascend 950PR&950DT products</term>              |     ×     |
| <term>Atlas A3 products</term>                         |     ×     |
| <term>Atlas A2 products</term>                         |     ×     |
| <term>Atlas 200I/500 A2 inference products</term>             |     ×     |
| <term>Atlas inference products</term>                  |     ×     |
| <term>Atlas training products</term>                  |     ×     |
| <term>KirinX90 processor series products</term>             |     ×     |
| <term>Kirin9030 processor series products</term>            |     ×     |

## Function

- Operator function: fused operator that combines the SwiGLU activation function with HiFloat4 block quantization. It first applies the SwiGLU activation to the input, then performs block-based HiFloat4 quantization on the result, outputting an FP4 quantized tensor and the corresponding HIFLOAT4_SCALE scale factors.

- Formulas when swiglu_mode is 0:

  $$
  swigluOut_i = Swish(A_i) \times B_i
  $$

  $$
  y, hif4Scale = HiF4Quant(swigluOut_i)
  $$

  where $A_i$ denotes the first half of $x_i$ (or the second half, decided by activate_left), and $B_i$ denotes the other half of $x_i$.

- Formulas when swiglu_mode is 1:

  $$
  x\_glu = x\_glu.clamp(max=clamp_limit)
  $$

  $$
  x\_linear = x\_linear.clamp(min=-clamp_limit, max=clamp_limit)
  $$

  $$
  out\_glu = x\_glu \times sigmoid(glu_alpha \times x\_glu)
  $$

  $$
  swigluOut_i = out\_glu \times (x\_linear + glu_bias)
  $$

  $$
  y, hif4Scale = HiF4Quant(swigluOut_i)
  $$

  where $x\_glu$ denotes the even-index part of $x_i$, and $x\_linear$ denotes the odd-index part of $x_i$.

- HiFloat4 quantization logic (block-wise, block size = 64; the Level-2/3 decision thresholds below use scale_alg=0 (mse_first); for scale_alg=1 (unbiased), thresholds become 3.75/1.875):

  - The SwiGLU output is split into blocks of 64 elements each (denoted $V_{64}$), and the quantization parameters are computed independently per block.

  **Step 1: hierarchical maximum**

  $$
  V_{max16}[k] = \max_{j=0}^{3} |V_{64}[4k+j]|, \quad k = 0,1,\ldots,15 \quad \text{(max of absolute values over each group of 4 adjacent elements, 16 values in total)}
  $$

  $$
  V_{max8}[m] = \max(V_{max16}[2m],\; V_{max16}[2m+1]), \quad m = 0,1,\ldots,7 \quad \text{(max of each adjacent pair, 8 values in total)}
  $$

  $$
  V_{max} = \max_{m=0}^{7} V_{max8}[m] \quad \text{(maximum absolute value of the whole block)}
  $$

  **Step 2: Level-1 scale factor (E6M2 format)**

  $$
  SF = V_{max} \times \frac{1}{7} \quad \text{(BF16 constant multiplication)}
  $$

  $$
  e8 = \text{Cast}_{fp8\_e6m2}(SF) \quad \text{(BF16 -> E6M2 format conversion)}
  $$

  $$
  SF_{rec} = \frac{1}{SF} \quad \text{(BF16 reciprocal)}
  $$

  **Step 3: Level-2 scale factor (8 E1 bits, shared by 8 elements each)**

  $$
  E1\_8[m] = \begin{cases} 1, & V_{max8}[m] \times SF_{rec} \geq 4 \\ 0, & \text{otherwise} \end{cases}, \quad m = 0,1,\ldots,7
  $$

  **Step 4: Level-3 scale factor (16 E1 bits, shared by 4 elements each)**

  $$
  E1\_16[k] = \begin{cases} 1, & V_{max16}[k] \times SF_{rec} \times 2^{-E1\_8[\lfloor k/2 \rfloor]} \geq 2 \\ 0, & \text{otherwise} \end{cases}, \quad k = 0,1,\ldots,15
  $$

  **Step 5: quantized output (E1M2 format, saturating on overflow)**

  $$
  V_{in} = V_{64} \times SF_{rec} \times 2^{-E1\_8} \times 2^{-E1\_16} \quad \text{(element-wise scaling)}
  $$

  $$
  y = \text{SatCast}_{fp4x2\_e1m2}(V_{in}) \quad \text{(BF16 -> E1M2 format conversion, saturating on overflow)}
  $$

  **Scale output assembly**: the scale of each block is of the HIFLOAT4_SCALE type, encoded from the combination of e8 (E6M2), E1\_8 (8 bits) and E1\_16 (16 bits), 4 bytes = 32 bits in total.

## Parameters

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 120px">
  <col style="width: 100px">
  <col style="width: 380px">
  <col style="width: 280px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data type</th>
      <th>Data format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td>Input tensor; the size along the activate_dim dimension must be a multiple of 2, and the last dimension must be divisible by 128</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>group_index</td>
      <td>Optional input</td>
      <td>MoE group index, a 1-D tensor with shape [groupNum], 1 <= groupNum <= 512</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>activate_dim</td>
      <td>Attribute</td>
      <td>Split dimension of the SwiGLU; currently only the last axis of x is supported; pass -1 or (number of x dims - 1)</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>activate_left</td>
      <td>Attribute</td>
      <td>Whether the SwiGLU activates the left half or the right half</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>swiglu_mode</td>
      <td>Attribute</td>
      <td>SwiGLU computation mode: 0 = conventional left/right split, 1 = even/odd interleaved variant</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>clamp_limit</td>
      <td>Attribute</td>
      <td>Gate clamp limit of the variant SwiGLU; must be greater than 0 when swiglu_mode=1</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>glu_alpha</td>
      <td>Attribute</td>
      <td>Scaling parameter of the variant SwiGLU, effective when swiglu_mode=1</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>glu_bias</td>
      <td>Attribute</td>
      <td>Bias parameter of the variant SwiGLU, effective when swiglu_mode=1</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>Attribute</td>
      <td>Axis of the block quantization; currently only the last axis of x is supported; pass -1 or (number of x dims - 1)</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale_alg</td>
      <td>Attribute</td>
      <td>HiFloat4 scale algorithm: 0 = mse_first (when unspecified, biased, Level-2/3 decision thresholds 4/2, higher grid utilization with better MSE, recommended for PTQ inference); 1 = unbiased (thresholds 3.75/1.875, i.e. the RNE midpoints, eliminating the saturation truncation bias in the [3.5,4)/[1.75,2) intervals, recommended for training)</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Quantized HiFloat4 output tensor; each byte contains 2 fp4x2_e1m2 elements</td>
      <td>HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>Output</td>
      <td>FP32 scale factor of each quantization block; the second-to-last dimension is ceil(y[-1] / 64) and the last dimension is fixed to [1]</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- The input x supports 2-D to 7-D tensors; the size along the dimension specified by activate_dim must be divisible by 2.
- The last dimension of the input x must be divisible by 128.
- Only the combination where activate_dim and axis both point to the last axis of x is currently implemented. For an n-D input, both parameters accept -1 or n-1.
- The HiFloat4 quantization block size is fixed at 64 and cannot be changed.
- scale_alg supports only 0 (mse_first) or 1 (unbiased); when unspecified, 0 is used; other values raise an error. Under both modes the SF computation, the scale output format, and the dequantization computation are completely identical.
- The last dimension of the output y equals half of the last dimension of the input x.
- The second-to-last dimension of the output scale is ceil(y[-1] / 64), and the last dimension is fixed to [1].
- The sum of all elements of group_index must not exceed the product of the non-tail axes of the input x, and every element must be greater than 0.

## Invocation Description

| Invocation method | Sample | Description |
| :------- | :------- | :--- |
| aclnn invocation | [test_aclnn_swiglu_hi_f4_quant](./examples/arch92/test_aclnn_swiglu_hi_f4_quant.cpp) | Invokes the SwigluHiF4Quant operator through the [aclnnSwigluHiF4Quant](./docs/aclnnSwigluHiF4Quant.md) API. |
