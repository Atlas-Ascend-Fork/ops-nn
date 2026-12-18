# DynamicBlockMxQuant

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                             |    √     |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    ×     |
| <term>Atlas A2 products</term> |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Function

- Operator function: converts the input variable to the destination data type through MX quantization, using data blocks (32\*32) as the basic blocks. In each basic block, based on the value of scale_alg, a different scale algorithm computes the quantization parameter scale (1\*1) of the current block, which is broadcast to scale1 (32\*1) and scale2 (1\*32) as outputs. Meanwhile, each value in the basic block is divided by scale and converted to the corresponding dst_type according to round_mode, producing the quantized result y.

- Formula:
    - Scenario 1: when scale_alg is 0:
      - Group the input x into basic blocks of data blocks (32\*32). The values in one data block $\{\{V_i\}_{i=1}^{32*32}\}$ are quantized to $\{scale, \{P_i\}_{i=1}^{32*32}\}$.

        $$
        shared\_exp = floor(log_2(max_i(|V_i|))) - emax
        $$

        $$
        scale = 2^{shared\_exp}
        $$

        $$
        P_i = cast\_to\_dst\_type(V_i/scale, round\_mode), \space i\space from\space 1\space to\space 32*32
        $$

      - Meanwhile, scale (1\*1) is broadcast to scale1 (32\*1) and scale2 (1\*32) as the outputs scale1 and scale2. The quantized $P_{i}$ values form the output y at the positions of the corresponding $V_{i}$ values.

      - emax: the exponent bits of the largest normal number of the corresponding data type.

        |   DataType    | emax |
        | :-----------: | :--: |
        |  FLOAT4_E2M1  |  2   |
        |  FLOAT4_E1M2  |  0   |
        | FLOAT8_E4M3FN |  8   |
        |  FLOAT8_E5M2  |  15  |

    - Scenario 2: when scale_alg is 1, only FLOAT8_E4M3FN and FLOAT8_E5M2 are supported (cuBLAS ceil implementation):
      - Group the input x into basic blocks of data blocks (32\*32). Find the maximum absolute value $Amax$ of the numeric values in the block, map it to the full scale of the target type, and round the exponent up:
        $$
        S_{fp32} = \frac{Amax}{Amax(DType)},\quad scale = 2^{\lceil log_2(S_{fp32}) \rceil}
        $$
      - The remaining steps are the same as those in Scenario 1 ($P_i = cast\_to\_dst\_type(V_i/scale, round\_mode)$, and scale is broadcast to scale1/scale2 as the outputs).
      - When max_low_bound > 0, clamp the lower bound of $Amax$ first (blocks whose elements are all zero are not clamped): $Amax = max(Amax, max\_low\_bound)$.
      - $Amax(DType)$ is 448 for FLOAT8_E4M3FN and 57344 for FLOAT8_E5M2.

    - Scenario 3: when scale_alg is 2, only the FLOAT4_E2M1 type is involved:
      - Note: when scale_alg=2 and the input is FLOAT16/FLOAT32, the scale is computed in FP32 precision (BF16 input keeps BF16 precision).
      - Split the long vector into blocks of length k. Compute a block scaling factor $S_{fp32}^b$ for each block separately, then map all elements in the block to the target low-precision type FP8 using the same $S_{fp32}^b$. If the last block has fewer than k elements, treat the missing values as 0 and process the block as a full block.
      - Find the maximum absolute value of the values in the block:
      $$
      Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
      $$
      - Introduce the new attribute dst_type_max. dst_type_max is of type float and defaults to 0. In the default output, it indicates that max_type is the maximum value of the target data type. If another value is passed in, the scale must be computed based on the passed-in value. The valid values are 0.0 or 6.0-12.0, and this value can be set only in the FLOAT4_E2M1 scenario; 0.0/6.0/7.0 use the bit-domain fast path, other values use the general FP32 path.
      - Map FP32 to the range representable by the target data type FLOAT4_E2M1.
      $$
      S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{dst\_type\_max}
      $$
      - Convert the block scaling factor $S_{fp32}^b$ to the scaling value $S_{ue8m0}^b$ representable in FP8 format.
      - Extract the unbiased exponent $E_{int}^b$ and the mantissa $M_{fixp}^b$ from the floating-point block scaling factor $S_{fp32}^b$.
      - To prevent overflow during quantization, round the exponent up and keep it within the range representable by FP8:
      $$
      E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a normal number, } E_{int}^b < 254 \text{, and } M_{fixp}^b > 0 \\ E_{int}^b, & \text{otherwise} \end{cases}
      $$
      - Compute the block scaling factor: $S_{ue8m0}^b=2^{E_{int}^b}$
      - Compute the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
      - Apply the final step of quantization. For each element in the block, $d^i = DType(d_{fp32}^i \cdot R_{fp32}^n)$. The quantization result of the final output is $\left(S^b, [d^i]_{i=1}^k\right)$, where $S^b$ is the scaling factor of the block, that is, $S_{ue8m0}^b$, and $[d^i]_{i=1}^k$ is the quantized data in the block.

## Parameters

  | Parameter Name | Input/Output/Attribute | Description | Data type | Data format |
  | ----- | ----- |----- |----- |----- |
  | x | Input | Represents the input x, corresponding to $V_i$ in the formula.<br>When dst_type is FLOAT4_E2M1 or FLOAT4_E1M2, the last dimension of x must be even. | FLOAT16, BFLOAT16, FLOAT32 | ND |
  | round_mode  | Optional attribute | Represents the data conversion mode, corresponding to round_mode in the formula.<br>When dst_type is 40/41, corresponding to the output y data types FLOAT4_E2M1/FLOAT4_E1M2, {"rint", "floor", "round"} is supported;<br>When dst_type is 35/36, corresponding to the output y data types FLOAT8_E5M2/FLOAT8_E4M3FN, only {"rint"} is supported;<br>When a null pointer is passed in, the "rint" mode is used. | STRING | - |
  | dst_type | Optional attribute | Specifies the data type of y after conversion. Supported values are {35, 36, 40, 41}, corresponding to FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, and FLOAT4_E1M2, respectively; default is 40 (DT_FLOAT4_E2M1). | INT64 | - |
  | scale_alg | Optional attribute | Specifies the scale computation method. Supported values are 0, 1, and 2: 0 represents the OCP Microscaling Formats (Mx) Specification implementation, 1 represents the cuBLAS ceil implementation (only for dst_type FLOAT8_E4M3FN/FLOAT8_E5M2), and 2 represents the Dynamic Dtype Range implementation (only for dst_type FLOAT4_E2M1); default is 0. | INT64 | - |
  | dst_type_max | Optional attribute | Specifies the maximum value used for the target data type when scale_alg=2 and dst_type is FLOAT4_E2M1. Supported values are 0.0 or 6.0-12.0; the default is 0.0, which uses the maximum value of the target data type. | FLOAT | - |
  | max_low_bound | Optional attribute | Lower bound of the maximum absolute value computed for each data block, effective when scale_alg=1. The value is clamped as Amax = max(Amax, max_low_bound); blocks whose elements are all zero are not affected. Must be a non-negative finite number, and must be 0.0 when scale_alg is not 1. | FLOAT | - |
  | y | Output | Represents the result corresponding to the quantized input x, corresponding to $P_i$ in the formula.<br>The shape is the same as that of the input x. | FLOAT4_E2M1, FLOAT4_E1M2, FLOAT8_E4M3FN, FLOAT8_E5M2 | ND |
  | scale1 | Output | Represents the quantization scale for each 32-element block along the -1 axis. Its shape is x.shape[:-1] + [ceil(ceil(x.shape[-1] / 32) / 2), 2], where the last two dimensions store adjacent block scales in pairs; pad an incomplete pair with 0. | FLOAT8_E8M0 | ND |
  | scale2 | Output | Represents the quantization scale for each 32-element block along the -2 axis. Its shape is x.shape[:-2] + [ceil(ceil(x.shape[-2] / 32) / 2), x.shape[-1], 2], where the last dimension stores adjacent block scales in pairs; pad an incomplete pair with 0. The scale2 output also requires interleaving every two rows. | FLOAT8_E8M0 | ND |

## Constraints

 - The shape constraints on x, scale1, and scale2 are as follows:
    - The dimensions of x should be 2 to 3.
    - rank(scale1) = rank(x) + 1.
    - rank(scale2) = rank(x) + 1.
    - scale1.shape[-2] = (ceil(x.shape[-1] / 32) + 2 - 1) / 2.
    - scale2.shape[-3] = (ceil(x.shape[-2] / 32) + 2 - 1) / 2.
    - scale1.shape[-1] = 2.
    - scale2.shape[-1] = 2.
    - The other dimensions are the same as those of the input x.
    - Example: when the shape of the input x is [B, M, N] and the destination data type is an FP8 type, the shape of the corresponding y is [B, M, N], the shape of scale1 is [B, M, ceil(N/64), 2], and the shape of scale2 is [B, ceil(M/64), N, 2].

## Invocation Description

| Invocation method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_dynamic_block_mx_quant](examples/arch35/test_aclnn_dynamic_block_mx_quant.cpp) | Invokes the DynamicBlockMxQuant operator through the [aclnnDynamicBlockMxQuant](docs/aclnnDynamicBlockMxQuant_en.md) API. |
| aclnn API (with max_low_bound) | [test_aclnn_dynamic_block_mx_quant_v2](examples/arch35/test_aclnn_dynamic_block_mx_quant_v2.cpp) | Invokes the operator through the [aclnnDynamicBlockMxQuantV2](docs/aclnnDynamicBlockMxQuantV2_en.md) API with the max_low_bound attribute. |
| torchAPI invocation | [dynamic_block_quant](../../torch_extension/cann_ops_nn/ops/quant/dynamic_block_quant/dynamic_block_quant.py) | Invokes the operator through cann_ops_nn.dynamic_block_quant (`quant_mode=0`, MX quantization; ACLNN V1 when max_low_bound is omitted, V2 when provided); supports eager and torchair graph mode. Install the torch extension wheel and run directly; see [torchapi_dynamic_block_mx_quant](docs/torchapi_dynamic_block_mx_quant_en.md). |
| Graph mode | [test_geir_dynamic_block_mx_quant](examples/test_geir_dynamic_block_mx_quant.cpp) | Invokes the DynamicBlockMxQuant operator through graph construction using the [operator IR](op_graph/dynamic_block_mx_quant_proto.h).         |
