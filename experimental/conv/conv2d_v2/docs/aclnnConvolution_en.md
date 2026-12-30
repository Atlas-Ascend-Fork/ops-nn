# aclnnConvolution

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:51:09.689Z pushedAt=2026-11-25T07:56:35.265Z nl=2 -->

## Applicable Products

<!-- npu="960" id11 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id11 -->
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: Implements convolution, supporting 1D convolution, 2D convolution, and 3D convolution, as well as transposed convolution, dilated convolution, and grouped convolution.
  When the input parameter is `transposed = True`, transposed convolution or fractionally-strided convolution is used. It can be viewed as the gradient or reverse operation of non-transposed convolution (`transposed=false`), that is, recovering the input shape from the output shape of the convolution while keeping the connectivity pattern compatible with the convolution. Its parameters are similar to those of non-transposed convolution, including the number of input channels, the number of output channels, kernel size, stride, padding, output padding, groups, bias, dilation, etc.

- Formula:

  Assume that the shape of the input is $(N, C_{\text{in}}, D, H, W)$, the shape of (weight) is $(C_{\text{out}}, C_{\text{in}}, K_d, K_h, K_w)$, and the shape of the output is $(N, C_{\text{out}}, D_{\text{out}}, H_{\text{out}}, W_{\text{out}})$, where $N$ denotes the batch size, $C$ is the number of channels, $D$, $H$, and $W$ are the depth, height, and width of the sample, respectively, and $K_d$, $K_h$, and $K_w$ are the depth, height, and width of the convolution kernel, respectively. Then the output is represented as:

  $$
  \text{output}(N_i, C_{\text{out}_j}, D_{\text{out}}, H_{\text{out}}, W_{\text{out}}) = \sum_{k = 0}^{C_{\text{in}} - 1} \text{weight}(C_{\text{out}_j}, k) \star \text{input}(N_i, k) + \text{bias}(C_{\text{out}_j})
  $$

  where $\star$ represents the convolution computation. It depends on the dimension of the convolution input and the convolution type (dilated convolution (`dilations` > 1), grouped convolution (`groups` > 1)). $N$ represents the batch size, $C$ represents the number of channels, and $D$, $H$, and $W$ represent the depth, height, and width respectively. The formulas for the corresponding output dimensions are as follows:

  - When the parameter `transposed = False`:

    $$
    D_{\text{out}}=[(D + 2 \times padding[0] - dilation[0] \times (K_d - 1) - 1 ) / stride[0]] + 1 \\
    H_{\text{out}}=[(H + 2 \times padding[1] - dilation[1] \times (K_h - 1) - 1 ) / stride[1]] + 1 \\
    W_{\text{out}}=[(W + 2 \times padding[2] - dilation[2] \times (K_w - 1) - 1 ) / stride[2]] + 1
    $$

  - When the parameter `transposed = True`:

    $$
    D_{\text{out}}=(D - 1) \times \text{stride}[0] - 2 \times \text{padding}[0] + \text{dilation}[0]
              \times (K_d - 1) + \text {outputPadding}[0] + 1 \\
    H_{\text{out}}=(H - 1) \times \text{stride}[1] - 2 \times \text{padding}[1] + \text{dilation}[1]
              \times (K_h - 1) + \text {outputPadding}[1] + 1 \\
    W_{\text{out}}=(W - 1) \times \text{stride}[2] - 2 \times \text{padding}[2] + \text{dilation}[2]
              \times (K_w - 1) + \text {outputPadding}[2] + 1
    $$

## Prototype

Each operator is divided into a <a href="../../../../docs/en/context/two_phase_api.md">two-phase API</a>. You must first call the aclnnConvolutionGetWorkspaceSize API to obtain the workspace size required for computation and the executor that includes the operator computation process, and then call the aclnnConvolution API to execute the computation.

```cpp
aclnnStatus aclnnConvolutionGetWorkspaceSize(
    const aclTensor       *input,
    const aclTensor       *weight,
    const aclTensor       *bias,
    const aclIntArray     *stride,
    const aclIntArray     *padding,
    const aclIntArray     *dilation,
    bool                   transposed,
    const aclIntArray     *outputPadding,
    const int64_t          groups,
    aclTensor             *output,
    int8_t                 cubeMathType,
    uint64_t              *workspaceSize,
    aclOpExecutor         **executor)
```

```cpp
aclnnStatus aclnnConvolution(
    void            *workspace,
    const uint64_t   workspaceSize,
    aclOpExecutor   *executor,
    aclrtStream      stream)
```

## aclnnConvolutionGetWorkspaceSize

- **Parameters**

  <table>
  <tr>
  <th style="width:220px">Parameter</th>
  <th style="width:120px">Input/Output</th>
  <th style="width:300px">Description</th>
  <th style="width:350px">Instruction</th>
  <th style="width:212px">Data Type</th>
  <th style="width:180px">Data Format</th>
  <th style="width:120px">Dimension (shape)</th>
  <th style="width:145px">Non-contiguous Tensor</th>
  </tr>
  <tr>
  <td>input (aclTensor*)</td>
  <td>Input</td>
  <td>The input in the formula, representing the convolution input.</td>
  <td><ul><li>Empty tensor is supported.</li><li>The data type must satisfy the data type deduction rules with weight (see <a href="../../../../docs/en/context/deduction_relationship.md">deduction relationship</a> and <a href="#constraints">Constraints</a>).</li></ul></td>
  <td>FLOAT, FLOAT16, BFLOAT16, HIFLOAT8, FLOAT8_E4M3FN</td>
  <td>NCL, NCHW, NCDHW</td>
  <td>3-5</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>weight (aclTensor*)</td>
  <td>Input</td>
  <td>The weight in the formula, representing the convolution weight.</td>
  <td><ul><li>Empty tensor is supported.</li><li>The data type must satisfy the data type deduction rules with input (see <a href="../../../../docs/en/context/deduction_relationship.md">deduction relationship</a> and <a href="#constraints">Constraints</a>).</li></ul></td>
  <td>FLOAT, FLOAT16, BFLOAT16, HIFLOAT8, FLOAT8_E4M3FN</td>
  <td>NCL, NCHW, NCDHW</td>
  <td>3-5</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>bias (aclTensor*)</td>
  <td>Input</td>
  <td>The bias in the formula, representing the convolution bias.</td>
  <td><ul><li>For the case without bias, nullptr can be passed in.</li><li>When transposed=false, it is one-dimensional and its value is equal to the first dimension of weight. When transposed=true, it is one-dimensional and its value is equal to weight.shape[1] * groups.</li></ul></td>
  <td>FLOAT, FLOAT16, BFLOAT16</td>
  <td>ND, NCL, NCHW, NCDHW</td>
  <td>1-5</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>stride (aclIntArray*)</td>
  <td>Input</td>
  <td>The convolution scanning stride.</td>
  <td>The array length must be equal to the dimension of input minus 2, and each value should be greater than 0.</td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>padding (aclIntArray*)</td>
  <td>Input</td>
  <td>The padding applied to input.</td>
  <td>When the dimension of input is 3 and transposed=false, the padding array length must be equal to 1 or 2. If the length is 2, the two values indicate the front and back padding respectively, and the output formula needs to use the two padding values accordingly. When the dimension of input is 3 and transposed=true, the padding array length must be equal to 1. When the dimension of input is 4, the padding array length must be equal to 2 or 4. If the length is 4, the four values indicate the front and back padding of H and the front and back padding of W respectively, and the output formula needs to use the four padding values accordingly. When the dimension of input is 5, the padding array length must be equal to 3. The padding value should be greater than or equal to 0.</td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>dilation (aclIntArray*)</td>
  <td>Input</td>
  <td>The spacing between elements in the convolution kernel.</td>
  <td>The array length must be equal to the dimension of input minus 2, and each value should be greater than 0.</td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>transposed (bool)</td>
  <td>Input</td>
  <td>Whether it is a transposed convolution.</td>
  <td>-</td>
  <td>BOOL</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>outputPadding (aclIntArray*)</td>
  <td>Input</td>
  <td>Padding added to all sides of the output in transposed convolution.</td>
  <td>This parameter is ignored when transposed=false. The array length must equal the dimension of input minus 2. The value must be greater than or equal to 0 and less than the corresponding value of stride or dilation.</td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>groups (int64_t)</td>
  <td>Input</td>
  <td>Represents the number of block connections from input channels to output channels.</td>
  <td>The value must be within the range of [1,65535], and groups * the C dimension of weight must be equal to the C dimension of input.</td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>output (aclTensor*)</td>
  <td>Output</td>
  <td>Represents the convolution output.</td>
  <td><ul><li>Empty tensor is supported.</li><li>When transposed=false, output may have a data type different from the resulting data type after deduction of input and weight.</li><li>When transposed=true and output is FLOAT, the data type must be consistent with the resulting data type after deduction of input and weight.</li><li>For the FLOAT, FLOAT16, and BFLOAT16 data types, when transposed=true and output is not FLOAT, output may have a different supported data type, for example, FLOAT input with FLOAT16 output, FLOAT input with BFLOAT16 output, or FLOAT16 input with BFLOAT16 output. The computation uses the data type after deduction of input and weight, and the result is then converted to the output data type, which may cause precision loss.</li><li>When transposed=false, the number of channels equals the first dimension of weight; when transposed=true, the number of channels equals weight.shape[1] * groups. Other dimensions are greater than or equal to 0.</li></ul></td>
  <td>FLOAT, FLOAT16, BFLOAT16, HIFLOAT8, FLOAT8_E4M3FN</td>
  <td>NCL, NCHW, NCDHW</td>
  <td>3-5</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>cubeMathType (int8_t)</td>
  <td>Input</td>
  <td>Used to determine which computation logic the Cube unit should use for the operation.</td>
  <td><ul><li>If the input data type has a <a href="../../../../docs/en/context/deduction_relationship.md" target="_blank">deduction relationship</a>, this parameter processes the data type after deduction by default.</li>
    <li>The supported enumeration values are as follows:</li>
    <ul><li> 0 (KEEP_DTYPE): Maintain the input data type for computation.</li></ul>
    <ul><li> 1 (ALLOW_FP32_DOWN_PRECISION): Allow FLOAT to reduce precision for computation to improve performance.</li></ul>
    <ul><li> 2 (USE_FP16): Use FLOAT16 precision for computation.</li></ul>
    <ul><li> 3 (USE_HF32): Use HFLOAT32 (mixed precision) for computation.</li></ul></ul></td>
  <td>INT8</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>workspaceSize (uint64_t*)</td>
  <td>Output</td>
  <td>Returns the workspace size to be allocated on the Device side.</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>executor (aclOpExecutor**)</td>
  <td>Output</td>
  <td>Returns the op executor, which includes the operator computation process.</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see <a href="../../../../docs/en/context/aclnn_return_code.md">aclnn return code</a>.

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed; width: 1430px"><colgroup>
    <col style="width:250px">
    <col style="width:130px">
    <col style="width:1050px">
    </colgroup>
   <thead>

  <tr>
  <td>Return Value</td>
  <td>Error Code</td>
  <td>Description</td>
  </tr>  </thead>
  <tr>
  <td align="left">ACLNN_ERR_PARAM_NULLPTR</td>
  <td align="left">161001</td>
  <td align="left">The passed-in pointer-type input parameter is a null pointer.</td>
  </tr>
  <tr>
  <td rowspan="12" align="left">ACLNN_ERR_PARAM_INVALID</td>
  <td rowspan="12" align="left">161002</td>
  <td align="left">The data type and data format of input, weight, bias, and output are not within the supported range.</td>
  </tr>
  <tr><td align="left">The data types of input and output are inconsistent. Inconsistent data types are supported when transposed=false, or when the data types are FLOAT, FLOAT16, or BFLOAT16, transposed=true, and output is not FLOAT, and this type of error is not triggered. When transposed=true and output is FLOAT, the data types of input and output must be consistent.</td></tr>
  <tr><td align="left">The input shape of stride, padding, dilation, and outputPadding is incorrect.</td></tr>
  <tr><td align="left">The case where the groups input is incorrect.</td></tr>
  <tr><td align="left">The shape of output does not meet the infershape result.</td></tr>
  <tr><td align="left">The outputPadding value does not meet the requirements.</td></tr>
  <tr><td align="left">The cubeMathType is not within the supported range (only 0 to 3 are supported).</td></tr>
  <tr><td align="left">Among the empty tensors passed in for input, weight, bias, and output, those with some zero dimensions do not meet the requirements.</td></tr>
  <tr><td align="left">When transposed=false, the spatial scale of input after the padding operation is smaller than the spatial scale of weight (after dilation expansion, if dilation>1 exists).</td></tr>
  <tr><td align="left">When transposed=true, the shape of bias is not 1.</td></tr>
  <tr><td align="left">The case where stride and dilation are less than 0 does not meet the requirements.</td></tr>
  <tr><td align="left">The current processor does not support convolution.</td></tr>
  <tr>
  <td align="left">ACLNN_ERR_INNER_NULLPTR</td>
  <td align="left">561103</td>
  <td align="left">Internal API validation error, usually caused by the input data or attribute specifications not being within the supported range.</td>
  </tr>
  <tr>
  <td align="left">ACLNN_ERR_RUNTIME_ERROR</td>
  <td align="left">361001</td>
  <td align="left">The API call to the npu runtime API is abnormal, for example, SocVersion is not supported.</td>
  </tr>
  </table>

## aclnnConvolution

- **Parameters**

  <table>
  <tr>
  <th style="width:120px">Parameter</th>
  <th style="width:80px">Input/Output</th>
  <th>Description</th>
  </tr>
  <tr>
  <td>workspace</td>
  <td>Input</td>
  <td>The workspace memory address allocated on the Device side.</td>
  </tr>
  <tr>
  <td>workspaceSize</td>
  <td>Input</td>
  <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnConvolutionGetWorkspaceSize.</td>
  </tr>
  <tr>
  <td>executor</td>
  <td>Input</td>
  <td>The op executor, which includes the operator computation process.</td>
  </tr>
  <tr>
  <td>stream</td>
  <td>Input</td>
  <td>The Stream that specifies the task to execute.</td>
  </tr>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see <a href="../../../../docs/en/context/aclnn_return_code.md">aclnn return code</a>.

## Constraints

- Deterministic computation
  - aclnnConvolution defaults to a deterministic implementation.

<table style="undefined;table-layout: fixed; width: 1500px"><colgroup>
    <col style="width:150px">
    <col style="width:450px">
    <col style="width:400px">
    <col style="width:400px">
    <col style="width:550px">
    </colgroup>
   <thead>
    <tr>
     <th>Constraint Type</th>
     <!-- npu="A3,910b" id7 -->
     <th><term>Atlas A2 products</term>, <term>Atlas A3 products</term></th>
     <!-- end id7 -->
     <!-- npu="310b" id8 -->
     <th><term>Atlas 200I/500 A2 inference products</term></th>
     <!-- end id8 -->
     <!-- npu="310p" id9 -->
     <th><term>Atlas inference products</term></th>
     <!-- end id9 -->
     <!-- npu="950,960" id10 -->
     <th><term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term></th>
     <!-- end id10 -->
   </tr>
   </thead>
   <tbody>
   <tr>
     <th scope="row">input, weight</th>
     <td>        <ul><li>The data types of input and weight do not support HIFLOAT8 or FLOAT8_E4M3FN.</li></ul>
        <ul><li>For the conv2d and conv3d transposed=true use cases, weight H and W must be in the range [1,255], and the size of each of the other dimensions must be greater than or equal to 1.</li></ul>
        <ul><li>For the conv1d transposed=true use case, weight L must be in the range [1,255], and the size of each of the other dimensions must be greater than or equal to 1.</li></ul>
        <ul><li>For the conv3d transposed=false scenario, weight H and W must be in the range [1,511].</li></ul>
     </td>
     <td>
        The data types of input and weight do not support HIFLOAT8 and FLOAT8_E4M3FN.
     </td>
     <td>
        <ul><li>The data types of input and weight do not support BFLOAT16, HIFLOAT8, and FLOAT8_E4M3FN.</li></ul>
        <ul><li>The H and W dimension sizes of input should be less than or equal to 4096, and the D, H, and W dimension sizes of weight should be less than or equal to 255.</li></ul>
     </td>
     <td>
           The data types of input and weight support FLOAT, FLOAT16, BFLOAT16, and HIFLOAT8.
           <ul>
              <li>When transposed=true: the input data type additionally supports FLOAT8_E4M3FN. When the input data type is HIFLOAT8 or FLOAT8_E4M3FN, the data types of output and weight must be consistent with input. The N dimension greater than or equal to 0 is supported, and the size of each other dimension should be greater than or equal to 1. The weight data type additionally supports FLOAT8_E4M3FN, and the size of all dimensions should be greater than or equal to 0 (when the D, H, or W dimension is 0, the corresponding deduced output dimension must also be 0).</li>
              <li>When transposed=false: when the input data type is HIFLOAT8, the weight data type must be consistent with input. The N dimension greater than or equal to 0 is supported, the D, H, and W dimensions greater than or equal to 0 are supported (the case equal to 0 is supported only when the deduced D, H, and W dimensions of output are also equal to 0), and the C dimension greater than or equal to 0 is supported (the case equal to 0 is supported only when one of the deduced N, C, D, H, and W dimensions of output is equal to 0). The H and W sizes of weight should be within the range of [1,511]. The N dimension size should be greater than or equal to 0 (the case equal to 0 is supported only when the N dimensions of bias and output are also equal to 0). The support status of the C dimension size is consistent with the C dimension of input.</li>
            </ul>
     </td>
   </tr>
   <tr>
     <th scope="row">bias</th>
     <td>        <ul>
          <li>The data type of bias does not support HIFLOAT8 or FLOAT8_E4M3FN. The data type must be the same as those of input and weight.</li>
          <li>In conv1d, conv2d, and conv3d transposed=false scenarios, bias is converted to FLOAT for computation.</li>
        </ul>
     </td>
     <td>        <ul>
          <li>The bias data type does not support HIFLOAT8 or FLOAT8_E4M3FN. The data type must be the same as that of input and weight.</li>
          <li>In conv1d, conv2d, and conv3d transposed=false scenarios, bias is converted to FLOAT for computation.</li>
        </ul>
     </td>
     <td>        The bias data type does not support BFLOAT16, HIFLOAT8, or FLOAT8_E4M3FN. Only FLOAT16 is supported in the conv3d transposed=false scenario.
     </td>
     <td>
          The bias data type does not support HIFLOAT8 and FLOAT8_E4M3FN.
          <ul>
            <li>When transposed=true: when the input and weight data types are HIFLOAT8 and FLOAT8_E4M3FN, bias is not supported.</li>
            <li>When transposed=false: when the input and weight data types are HIFLOAT8, the bias data type will be converted to FLOAT to participate in computation.</li>
          </ul>
     </td>
   </tr>
   <tr>
     <th scope="row">stride</th>
     <td colspan="3">        In the conv3d transposed=true scenario, strideD must be greater than or equal to 1, and strideH and strideW must be in the range [1,63]. In conv1d and conv2d transposed=true scenarios, each value must be greater than or equal to 1. In the conv3d transposed=false scenario, strideH and strideW must be in the range [1,63].
     </td>
     <td>
        For conv3d with transposed=true, strideD, strideH, and strideW should be greater than or equal to 1. For conv3d with transposed=false, strideH and strideW should be within the range of [1,63], and strideD should be within the range of [1, 1000000].
     </td>
   </tr>
   <tr>
     <th scope="row">padding</th>
     <td colspan="3">        In the conv3d transposed=true scenario, paddingD must be greater than or equal to 0, and paddingH and paddingW must be in the range [0,255]. In conv1d and conv2d transposed=false scenarios, each value must be in the range [0,255]. In the conv3d transposed=false scenario, paddingH and paddingW must be in the range [0,255].
     </td>
     <td>
        For conv3d with transposed=true, paddingD, paddingH, and paddingW should be greater than or equal to 0. For conv3d with transposed=false, paddingH and paddingW should be within the range of [0,255], and paddingD should be within the range of [0, 1000000].
     </td>
   </tr>
   <tr>
     <th scope="row">dilation</th>
     <td colspan="3">        For conv1d, conv2d, and conv3d with transposed=true, each value must be in the range [1,255]. For conv3d with transposed=false, dilationH and dilationW must be in the range [1,255].
     </td>
     <td>
        For conv3d with transposed=true, dilationD, dilationH, and dilationW should be greater than or equal to 1. For conv3d with transposed=false, dilationH and dilationW should be within the range of [1,255], and dilationD should be within the range of [1, 1000000].
     </td>
   </tr>
   <tr>
     <th scope="row">cubeMathType</th>
     <td>
        <ul>
          <li>When it is 0 (KEEP_DTYPE), no input data type conversion is performed.</li>
          <li>When it is 1 (ALLOW_FP32_DOWN_PRECISION), when the input is FLOAT, conversion to HFLOAT32 for computation is allowed.</li>
          <li>When it is 2 (USE_FP16), when the input is BFLOAT16, this option is not supported.</li>
          <li>When it is 3 (USE_HF32), when the input is FLOAT, it is converted to HFLOAT32 for computation.</li>
        </ul>
     </td>
     <td>
        <ul>
          <li>When it is 0 (KEEP_DTYPE), no input data type conversion is performed.</li>
          <li>When it is 1 (ALLOW_FP32_DOWN_PRECISION), when the input is FLOAT, conversion to HFLOAT32 for computation is allowed.</li>
          <li>When it is 2 (USE_FP16), when the input is BFLOAT16, this option is not supported.</li>
          <li>When it is 3 (USE_HF32), when the input is FLOAT, it is converted to HFLOAT32 for computation.</li>
        </ul>
     </td>
     <td>
        <ul>
          <li>When it is 0 (KEEP_DTYPE), when the input is FLOAT, it is not supported yet.</li>
          <li>When it is 1 (ALLOW_FP32_DOWN_PRECISION), when the input is FLOAT, conversion to FLOAT16 for computation is allowed.</li>
          <li>When it is 2 (USE_FP16), when the input is BFLOAT16, this option is not supported.</li>
          <li>When it is 3 (USE_HF32), it is not supported yet.</li>
        </ul>
     </td>
     <td>
        <ul>
          <li>When it is 1 (ALLOW_FP32_DOWN_PRECISION), when the input is FLOAT, conversion to HFLOAT32 for computation is allowed.</li>
          <li>When it is 2 (USE_FP16), when the input is BFLOAT16, this option is not supported.</li>
          <li>When it is 3 (USE_HF32), when the input is FLOAT, it is converted to HFLOAT32 for computation.</li>
        </ul>
     </td>
   </tr>
   <tr>
     <th scope="row">Other constraints</th>
     <td>
        The size of each dimension of each group of tensors in input, weight, and bias should not be greater than 1000000.
     </td>
     <td>
        <ul>
          <li>Currently only 2D convolution is supported and only transposed equal to false is supported. 1D and 3D convolution are not supported yet.</li>
          <li>The size of each dimension of each group of tensors in input, weight, and bias should not be greater than 1000000.</li>
        </ul>
     </td>
     <td>        <ul>
          <li>1D and 2D Convolution are supported. For 3D Convolution, only FLOAT16 is supported when transposed=false.</li>
          <li>For each group of tensors in input, weight, and bias, the Dimension Size of each dimension should not be greater than 1000000.</li>
        </ul>
     </td>
     <td>        <ul>
          <li>When transposed is true, 1D, 2D, and 3D Convolution are supported, and empty tensors are supported. In this case, the computation behavior of gradients in the padding area depends on the input shape. Depending on the operator optimization strategy, gradients in the padding area may be directly set to 0.</li>
          <li>In the 1D/2D convolution scenarios with transposed=false, the size of each dimension of each group of tensors in input, weight, bias, and output must not exceed 1000000, and the W-axis dimensions of input, weight, and output support up to 10000000.</li>
          <li>When transposed is false, in the 2D convolution scenario, the product of the H and W dimensions of output, and in the 3D convolution scenario, the product of the D, H, and W dimensions of output, should not be greater than 4294967295 (the upper limit of uint32).</li>
        </ul>
     </td>
   </tr>
   </tbody>
  </table>

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_convolution.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define CHECK_FREE_RET(cond, return_expr) \
  do {                                    \
    if (!(cond)) {                        \
      Finalize(deviceId, stream);         \
      return_expr;                        \
    }                                     \
  } while (0)

#define LOG_PRINT(message, ...)      \
  do {                               \
    printf(message, ##__VA_ARGS__);  \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shape_size = 1;
  for (auto i: shape) {
    shape_size *= i;
  }
  return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // Boilerplate, resource initialization
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to allocate device-side memory
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

  // Call aclrtMemcpy to copy host-side data to the device-side memory
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Compute the strides of the contiguous tensor
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call the aclCreateTensor API to create aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_NCHW,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

void Finalize(int32_t deviceId, aclrtStream& stream)
{
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
}

int aclnnConvolutionTest(int32_t deviceId, aclrtStream& stream)
{
  auto ret = Init(deviceId, &stream);
  // check: process according to your own needs
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the input and output. Custom construction is required according to the API definition.
  std::vector<int64_t> shapeInput = {2, 2, 2, 2};
  std::vector<int64_t> shapeWeight = {1, 2, 1, 1};
  std::vector<int64_t> shapeResult = {2, 1, 2, 2};
  std::vector<int64_t> convStrides;
  std::vector<int64_t> convPads;
  std::vector<int64_t> convOutPads;
  std::vector<int64_t> convDilations;

  void* deviceDataA = nullptr;
  void* deviceDataB = nullptr;
  void* deviceDataResult = nullptr;

  aclTensor* input = nullptr;
  aclTensor* weight = nullptr;
  aclTensor* result = nullptr;
  std::vector<float> inputData(GetShapeSize(shapeInput), 1);
  std::vector<float> weightData(GetShapeSize(shapeWeight), 1);
  std::vector<float> outputData(GetShapeSize(shapeResult), 1);
  convStrides = {1, 1};
  convPads = {0, 0};
  convOutPads = {0, 0};
  convDilations = {1, 1};

  // Create the input aclTensor
  ret = CreateAclTensor(inputData, shapeInput, &deviceDataA, aclDataType::ACL_FLOAT, &input);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> inputTensorPtr(input, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataAPtr(deviceDataA, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // Create the weight aclTensor
  ret = CreateAclTensor(weightData, shapeWeight, &deviceDataB, aclDataType::ACL_FLOAT, &weight);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> weightTensorPtr(weight, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataBPtr(deviceDataB, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // Create the out aclTensor
  ret = CreateAclTensor(outputData, shapeResult, &deviceDataResult, aclDataType::ACL_FLOAT, &result);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> outputTensorPtr(result, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataResultPtr(deviceDataResult, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  aclIntArray *strides = aclCreateIntArray(convStrides.data(), 2);
  std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> stridesPtr(strides, aclDestroyIntArray);
  CHECK_FREE_RET(strides != nullptr, return ACL_ERROR_INTERNAL_ERROR);
  aclIntArray *pads = aclCreateIntArray(convPads.data(), 2);
  std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> padsPtr(pads, aclDestroyIntArray);
  CHECK_FREE_RET(pads != nullptr, return ACL_ERROR_INTERNAL_ERROR);
  aclIntArray *outPads = aclCreateIntArray(convOutPads.data(), 2);
  std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> outPadsPtr(outPads, aclDestroyIntArray);
  CHECK_FREE_RET(outPads != nullptr, return ACL_ERROR_INTERNAL_ERROR);
  aclIntArray *dilations = aclCreateIntArray(convDilations.data(), 2);
  std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> dilationsPtr(dilations, aclDestroyIntArray);
  CHECK_FREE_RET(dilations != nullptr, return ACL_ERROR_INTERNAL_ERROR);

  // 3. Call the CANN operator library API. Modify it to the specific API.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // Call the first-phase API of aclnnConvolution
  ret = aclnnConvolutionGetWorkspaceSize(input, weight, nullptr, strides, pads, dilations, false, outPads, 1, result, 1,
                                         &workspaceSize, &executor);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvolutionGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory according to the workspaceSize computed by the first-phase API
  void* workspaceAddr = nullptr;
  std::unique_ptr<void, aclError (*)(void *)> workspaceAddrPtr(nullptr, aclrtFree);
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    workspaceAddrPtr.reset(workspaceAddr);
  }
  // Call the second-phase API of aclnnConvolution
  ret = aclnnConvolution(workspaceAddr, workspaceSize, executor, stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvolution failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronously wait for the task execution to finish
  ret = aclrtSynchronizeStream(stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value and copy the result on the device-side memory to the host side. Modify it according to the API definition of the specific API.
  auto size = GetShapeSize(shapeResult);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), deviceDataResult,
                    size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  return ACL_SUCCESS;
}

int main() {
  // 1. (Boilerplate) device/stream initialization. See the acl API manual.
  // Fill in deviceId according to your actual device
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = aclnnConvolutionTest(deviceId, stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvolutionTest failed. ERROR: %d\n", ret); return ret);

  Finalize(deviceId, stream);
  return 0;
}
```
