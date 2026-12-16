# aclnnConvolutionBackward

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:49:38.903Z pushedAt=2026-11-25T07:56:35.256Z nl=2 -->

## Applicable Products

<!-- npu="960" id12 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id12 -->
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
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Supported
<!-- end id6 -->

## Function

- Description: Backward propagation of convolution. Computes the gradients of the input, weight, and bias based on the output mask settings. This function supports 1D, 2D, and 3D convolution.

- Formula:

  The relationship between the input ($N,C_{in},D_{in},H_{in},W_{in}$), output ($N,C_{out},D_{out},H_{out},W_{out}$), convolution stride ($stride$), convolution kernel size ($kernelSize$, $kD$, $kH$, $kW$), and dilation parameter ($dilation$) is:

  $$
    D_{out}=\lfloor \frac{D_{in}+2*padding[0]-dilation[0] * (kernelSize[0] - 1) - 1}{stride[0]}+1 \rfloor
  $$

  $$
    H_{out}=\lfloor \frac{H_{in}+2*padding[1]-dilation[1] * (kernelSize[1] - 1) - 1}{stride[1]}+1 \rfloor
  $$

  $$
    W_{out}=\lfloor \frac{W_{in}+2*padding[2]-dilation[2] * (kernelSize[2] -1) -1}{stride[2]}+1 \rfloor
  $$

  Convolution backward propagation computes the gradients of the input tensor $x$ (input in the function prototype), kernel weight tensor $w$ (weight in the function prototype), and bias $b$ for the convolution forward operation.

  - For the gradient of $x$, $\frac{\partial L}{\partial x}$ (corresponding to the gradInput parameter in the function prototype):

    $$
    \frac{\partial L}{\partial x_{n, c_{in}, i, j}} = \sum_{c_{out}=1}^{C_{out}} \sum_{p=1}^{k_H} \sum_{q=1}^{k_W} \frac{\partial L}{\partial y_{n, c_{out}, i-p, j-q}}\cdot w_{c_{out}, c_{in}, p, q}
    $$

    Where $L$ is the loss function, and $\frac{\partial L}{\partial y}$ is the gradient of the loss function $L$ with respect to the output tensor $y$ (corresponding to the gradOutput parameter in the function prototype).

  - For the gradient of $w$, $\frac{\partial L}{\partial w}$ (corresponding to the gradWeight parameter in the function prototype):

    $$
    \frac{\partial L}{\partial w_{c_{out}, c_{in}, p, q}} = \sum_{n=1}^{N} \sum_{i=1}^{H_{out}} \sum_{j=1}^{W_{out}} x_{n, c_{in}, i \cdot s_H + p, j \cdot s_W + q} \cdot \frac{\partial L}{\partial y_{n, c_{out}, i, j}}
    $$

  - For the gradient of $b$, $\frac{\partial L}{\partial b}$ (corresponding to the gradBias parameter in the function prototype):

    $$
    \frac{\partial L}{\partial b_{c_{out}}} = \sum_{n=1}^{N}       \sum_{i=1}^{H_{out}} \sum_{j=1}^{W_{out}} \frac{\partial L}{\partial y_{n, c_{out}, i, j}}
    $$

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnConvolutionBackwardGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that includes the operator computation process, and then call the "aclnnConvolutionBackward" API to execute the computation.

```cpp
aclnnStatus aclnnConvolutionBackwardGetWorkspaceSize(
    const aclTensor     *gradOutput,
    const aclTensor     *input,
    const aclTensor     *weight,
    const aclIntArray   *biasSizes,
    const aclIntArray   *stride,
    const aclIntArray   *padding,
    const aclIntArray   *dilation,
    bool                 transposed,
    const aclIntArray   *outputPadding,
    int                  groups,
    const aclBoolArray  *outputMask,
    int8_t               cubeMathType,
    aclTensor           *gradInput,
    aclTensor           *gradWeight,
    aclTensor           *gradBias,
    uint64_t            *workspaceSize,
    aclOpExecutor      **executor)
```

```cpp
aclnnStatus aclnnConvolutionBackward(
    void                *workspace,
    uint64_t             workspaceSize,
    aclOpExecutor       *executor,
    const aclrtStream    stream)
```

## aclnnConvolutionBackwardGetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1567px"><colgroup>
    <col style="width:170px">
    <col style="width:120px">
    <col style="width:300px">
    <col style="width:330px">
    <col style="width:212px">
    <col style="width:100px">
    <col style="width:190px">
    <col style="width:145px">
    </colgroup>
    <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Instruction</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Dimension (shape)</th>
      <th>Non-contiguous Tensor</th>
      </tr></thead>
  <tbody>
    <tr>
      <td>gradOutput</td>
      <td>Input</td>
      <td>Gradient of the loss function L with respect to the output tensor y.</td>
      <td>
       <ul><li>Supports empty tensors.</li>
       <li>The data type and input, weight satisfy the data type deduction rules (see <a href="../../../docs/en/context/deduction_relationship.md" target="_blank">Deduction Relationship</a> and <a href="#constraints" target="_blank">Constraints</a>).</li>
       <li>The shape does not support broadcast and must satisfy the convolution input and output shape deduction relationship with input and weight.</li>
       <li>The data format must be consistent with input and gradInput.</li></ul>
      </td>
      <td>FLOAT, FLOAT16, BFLOAT16 (BFLOAT16 is not supported on Atlas inference products and Atlas training products)</td>
      <td>NCL, NCHW, NCDHW</td>
      <td>See <a href="#constraints" target="_blank">Constraints.</a></td>
      <td>√</td>
    </tr>
    <tr>
      <td>input</td>
      <td>Input</td>
      <td>x in the formula.</td>
      <td>
       <ul><li>Supports empty tensors.</li>
       <li>The data type and gradOutput, weight satisfy the data type deduction rules (see <a href="../../../docs/en/context/deduction_relationship.md" target="_blank">Deduction Relationship</a> and <a href="#constraints" target="_blank">Constraints</a>).</li>
       <li>The shape does not support broadcast and must satisfy the convolution input and output shape deduction relationship with gradOutput and weight.</li>
       <li>The data format must be consistent with gradOutput and gradInput.</li></ul>
      </td>
      <td>FLOAT, FLOAT16, BFLOAT16 (BFLOAT16 is not supported on Atlas inference products and Atlas training products)</td>
      <td>NCL, NCHW, NCDHW</td>
      <td>See <a href="#constraints" target="_blank">Constraints.</a></td>
      <td>√</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>Input</td>
      <td>w in the formula.</td>
      <td>
       <ul><li>Supports empty tensors.</li>
       <li>The data type and gradOutput, input satisfy the data type deduction rules (see <a href="../../../docs/en/context/deduction_relationship.md" target="_blank">Deduction Relationship</a> and <a href="#constraints" target="_blank">Constraints</a>).</li>
       <li>The shape does not support broadcast and must satisfy the convolution input and output shape deduction relationship with gradOutput and input.</li>
       <li>The data format must be consistent with gradWeight.</li></ul>
      </td>
      <td>FLOAT, FLOAT16, BFLOAT16 (BFLOAT16 is not supported on Atlas inference products and Atlas training products)</td>
      <td>NCL, NCHW, NCDHW</td>
      <td>See <a href="#constraints" target="_blank">Constraints.</a></td>
      <td>√</td>
    </tr>
    <tr>
      <td>biasSizes</td>
      <td>Input</td>
      <td>Shape of the bias during convolution forward.</td>
      <td>
       <ul><li>The array length is 1.</li>
       <li>In normal convolution, it equals [weight.shape[0]]. In transposed convolution, it equals [weight.shape[1] * groups].</li>
       <li>In the empty tensor scenario, when outputMask specifies that the gradient of bias needs to be computed, biasSizes cannot be nullptr.</li></ul>
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>×</td>
    </tr>
    <tr>
      <td>stride</td>
      <td>Input</td>
      <td>Stride of the convolution kernel moving on the input during backward propagation.</td>
      <td>
       <ul><li>For one-dimensional convolution backward, the array length must be 1.</li>
       <li>The array length is weight dimension minus 2, and the value must be greater than 0.</li></ul>
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>See <a href="#constraints" target="_blank">Constraints.</a></td>
      <td>×</td>
    </tr>
    <tr>
      <td>padding</td>
      <td>Input</td>
      <td>Padding for the input during backward propagation.</td>
      <td>
       <ul><li>For one-dimensional convolution backward, the array length must be 1.</li>
       <li>The array length can be weight dimension minus 2. In the 2d scenario, the array length can be 4.</li>
       <li>The value must be greater than or equal to 0.</li></ul>
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>See <a href="#constraints" target="_blank">Constraints.</a></td>
      <td>×</td>
    </tr>
    <tr>
      <td>dilation</td>
      <td>Input</td>
      <td>Dilation parameter during backward propagation.</td>
      <td>
       <ul><li>For one-dimensional convolution backward, the array length must be 1.</li>
       <li>The array length can be weight dimension minus 2.</li>
       <li>The value must be greater than 0.</li></ul>
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>See <a href="#constraints" target="_blank">Constraints.</a></td>
      <td>×</td>
    </tr>
    <tr>
      <td>transposed</td>
      <td>Input</td>
      <td>Flag that indicates whether transposed convolution is enabled. The bool value range is true and false. Transposed convolution is enabled when the value is True.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>×</td>
    </tr>
    <tr>
      <td>outputPadding</td>
      <td>Input</td>
      <td>Padding for the output during backward propagation.</td>
      <td>
        <ul><li>The array length can be weight dimension minus 2. The value range of each dimension satisfies [0, max(stride value of the corresponding dimension, dilation value of the corresponding dimension)).</li>
        <li>When transposed is False, each element value must be 0.</li></ul>
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>×</td>
    </tr>
    <tr>
      <td>groups</td>
      <td>Input</td>
      <td>Number of groups of input channels during backward propagation.</td>
      <td>
       Must satisfy groups * C dimension of weight = C dimension of input. The value range of groups is [1, 65535].
      </td>
      <td>INT32</td>
      <td>-</td>
      <td>-</td>
      <td>×</td>
    </tr>
    <tr>
      <td>outputMask</td>
      <td>Input</td>
      <td>
       <ul><li>Output mask parameter that specifies whether the output includes the gradients of input, weight, and bias.</li>
       <li>During backward propagation, the output mask parameter is the gradient at the position corresponding to True.</li></ul>
      </td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>×</td>
    </tr>
    <tr>
      <td>cubeMathType</td>
      <td>Input</td>
      <td>Used to determine which computation logic the Cube unit should use for computation.</td>
      <td>
       <ul><li>If the input data type has a <a href="../../../docs/en/context/deduction_relationship.md" target="_blank">deduction relationship</a>, this parameter processes the data type after deduction by default.</li>
       <li>The supported enumeration values are as follows:</li>
       <ul><li>0: KEEP_DTYPE, keep the input data type for computation.</li>
       <li>1: ALLOW_FP32_DOWN_PRECISION, allow the input data to be computed with reduced precision.</li>
       <li>2: USE_FP16, allow conversion to data type FLOAT16 for computation. When the input data type is FLOAT, convert to FLOAT16 for computation.</li>
       <li>3: USE_HF32, allow conversion to data type HFLOAT32 for computation. When the input is FLOAT16, FLOAT16 is still used for computation.</li></ul></ul>
      </td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>×</td>
    </tr>
    <tr>
      <td>gradInput</td>
      <td>Output</td>
      <td>Gradient of the loss function L with respect to the input tensor x.</td>
      <td>
       <ul><li>Supports empty tensors.</li>
       <li>The data type is consistent with input.</li>
       <li>The shape must be consistent with input. When input is an empty tensor, gradInput must also use the same empty shape.</li>
       <li>The data format must be consistent with input and gradOutput.</li></ul>
      </td>
      <td>FLOAT, FLOAT16, BFLOAT16 (BFLOAT16 is not supported on Atlas inference products and Atlas training products)</td>
      <td>NCL, NCHW, NCDHW</td>
      <td>-</td>
      <td>×</td>
    </tr>
    <tr>
      <td>gradWeight</td>
      <td>Output</td>
      <td>Gradient of the loss function L with respect to the convolution kernel weight tensor w.</td>
      <td>
       <ul><li>Supports empty tensors.</li>
       <li>The data format must be consistent with weight.</li></ul>
      </td>
      <td>FLOAT, FLOAT16, BFLOAT16 (BFLOAT16 is not supported on Atlas inference products and Atlas training products)</td>
      <td>NCL, NCHW, NCDHW</td>
      <td>-</td>
      <td>×</td>
    </tr>
    <tr>
      <td>gradBias</td>
      <td>Output</td>
      <td>Gradient of the loss function L with respect to bias b.</td>
      <td>
       <ul><li>Supports empty tensors.</li>
       <li>The data type is consistent with gradOutput.</li></ul>
      </td>
      <td>FLOAT, FLOAT16, BFLOAT16 (BFLOAT16 is not supported on Atlas inference products and Atlas training products)</td>
      <td>ND</td>
      <td>-</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>×</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Output</td>
      <td>Returns the op executor, which includes the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>×</td>
    </tr>
   </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed; width: 1430px"><colgroup>
    <col style="width:250px">
    <col style="width:130px">
    <col style="width:1050px">
    </colgroup>
   <thead>
    <tr>
     <th>Return Value</th>
     <th>Error Code</th>
     <th>Description</th>
   </tr>
   </thead>
   <tbody>

   <tr>
     <td>ACLNN_ERR_PARAM_NULLPTR</td>
     <td>161001</td>
     <td>The passed gradOutput, input, weight, biasSizes, stride, padding, dilation, outputPadding, outputMask, gradInput, gradWeight, or gradBias is a null pointer.</td>
   </tr>
   <tr>
   </tr>
   <tr>
     <td rowspan="9">ACLNN_ERR_PARAM_INVALID</td>
     <td rowspan="9">161002</td>
   </tr>
   <tr>
     <td>The data type of gradOutput, input, or weight is not within the supported range.</td>
   </tr>
   <tr>
     <td>The data format of gradOutput, input, or weight is not within the supported range.</td>
   </tr>
   <tr>
     <td>The shape of gradOutput, input, or weight does not meet the constraint.</td>
   </tr>
   <tr>
     <td>The shape of biasSizes, stride, padding, dilation, or outputPadding does not meet the constraint.</td>
   </tr>
   <tr>
     <td>For Atlas A2 and Atlas A3 series products in the 3D transposed=false scenario, when the D, H, and W dimensions of weight are all 1, stride is greater than 1 or padding is greater than 0.</td>
   </tr>
   <tr>
     <td>The condition groups * C dimension of weight = C dimension of input is not met.</td>
   </tr>
   <tr>
     <td>For the 2D transposed=false scenario, when outputMask[1]=true and the promoted data type of gradOutput, input, and weight is FLOAT32, the H or W dimension of weight or dilation is greater than or equal to 255.</td>
   </tr>
   <tr>
     <td>The current processor does not support convolution backward propagation.</td>
   </tr>
   <tr>
     <td>ACLNN_ERR_INNER_NULLPTR</td>
     <td>561103</td>
     <td>Internal API validation error, usually caused by the input data or attribute specifications not being within the supported range.</td>
   </tr>
   </tbody>

   </table>

## aclnnConvolutionBackward

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1400px"><colgroup>
       <col style="width:100px">
       <col style="width:100px">
       <col style="width:950px">
       </colgroup>
    <thead>
       <tr><th>Parameter</th><th>Input/Output</th><th>Description</th></tr>
    </thead>
    <tbody>
       <tr>
       <td>workspace</td>
       <td>Input</td>
       <td>Workspace memory address allocated on the Device side.</td>
       </tr>
       <tr>
       <td>workspaceSize</td>
       <td>Input</td>
       <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnConvolutionBackwardGetWorkspaceSize.</td>
       </tr>
       <tr>
       <td>executor</td>
       <td>Input</td>
       <td>Op executor, which includes the operator computation process.</td>
       </tr>
       <tr>
       <td>stream</td>
       <td>Input</td>
       <td>Stream that specifies the task to execute.</td>
       </tr>
    </tbody>
  </table>

- **Return value**

    aclnnStatus: return status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation

  <!-- npu="A3,910b,910" id7 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>, <term>Atlas training products</term>: aclnnConvolutionBackward defaults to a non-deterministic implementation. Deterministic computation can be enabled through aclrtSetSysParamOpt.
  <!-- end id7 -->
  <!-- npu="950,960" id8 -->
  - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: aclnnConvolutionBackward defaults to a deterministic implementation.
  <!-- end id8 -->

<table style="undefined;table-layout: fixed; width: 1400px"><colgroup>
  <col style="width: 150px">
  <col style="width: 430px">
  <col style="width: 430px">
  <col style="width: 390px">
  </colgroup>
   <thead>
    <tr>
     <th>Constraint Type</th>
     <!-- npu="950,960" id9 -->
     <th><term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term></th>
     <!-- end id9 -->
     <!-- npu="A3,910b" id10 -->
     <th><term>Atlas A2 products</term>, <term>Atlas A3 products</term></th>
     <!-- end id10 -->
     <!-- npu="910,310p" id11 -->
     <th><term>Atlas inference products</term>, <term>Atlas training products</term></th>
     <!-- end id11 -->
   </tr>
   </thead>
   <tbody>

   <tr>
     <th scope="row">Empty tensor constraint</th>
     <td colspan="2">
        <ul><li>The dimension of input must be 2 or more. The dimension of stride, padding, dilation, and outputPadding must equal input dimension minus 2, where padding can be 4-dimensional in 2D.</li>
        <li>When transposed=false, the D, H, and W dimension constraints satisfy Formula 1 (see the description below the table).</li>
        <li>When transposed=true:</li>
          <ul><li>The N axis of weight must be greater than 0.</li>
          <li>The N axis of weight must equal the C axis of input.</li></ul>
        </ul>
     </td>
     <td>-</td>
   </tr>
   <tr>
     <th scope="row">gradOutput constraint</th>
     <td>-</td>
     <td>
        In the 1d, 2d, and 3d transposed=false scenarios, the size of each dimension should be greater than or equal to 1. When input is an empty tensor, N, C, D, H, and W dimensions of 0 are supported.
     </td>
     <td>
        Empty tensors are not supported.
     </td>
   </tr>
   <tr>
     <th scope="row">input constraint</th>
     <td>
        <ul><li>transposed=true: supports empty tensors with N dimension of 0. When the N dimension is 0 and the empty tensor constraint is satisfied, DHW dimensions of 0 are also supported.</li>
        <li>transposed=false: supports empty tensors with N and C dimensions of 0 (when the C dimension is 0, the C dimension of weight must also be 0). When the N or C dimension is 0 and the empty tensor constraint is satisfied, DHW dimensions of 0 are also supported.</li></ul>
     </td>
     <td>
        In the 1d, 2d, and 3d transposed=false scenarios, the size of each dimension should be greater than or equal to 1.
          <ul><li>transposed=true: supports empty tensors with N dimension of 0. When the N dimension is 0 and the empty tensor constraint is satisfied, DHW dimensions of 0 are also supported.</li>
          <li>transposed=false: supports empty tensors with N and C dimensions of 0 (when the C dimension is 0, the C dimension of weight must also be 0). When the N or C dimension is 0 and the empty tensor constraint is satisfied, DHW dimensions of 0 are also supported.</li></ul>
     </td>
     <td>-</td>
   </tr>
   <tr>
     <th scope="row">weight constraint</th>
     <td>
        <ul><li>transposed=true: the size of H and W should be within the range of [1, 255], and the size of other dimensions should be greater than or equal to 1. When input is an empty tensor and the empty tensor constraint is satisfied, C, D, H, and W axes of 0 are supported.</li>
        <li>transposed=false: supports C dimension equal to 0 (when C is 0, the C dimension of input must also be 0), and the size of all dimensions should be greater than or equal to 1. When input is an empty tensor and the empty tensor constraint is satisfied, D, H, and W axes of 0 are supported.</li></ul>
     </td>
     <td>
        In the 2d and 3d transposed=false scenarios, the size of H and W should be within the range of [1, 255], and the size of other dimensions should be greater than or equal to 1. In the 1d transposed=false scenario, the size of L should be within the range of [1, 255], and the size of other dimensions should be greater than or equal to 1.
           <ul><li>transposed=true: when input is an empty tensor and the empty tensor constraint is satisfied, C, D, H, and W axes of 0 are supported.</li>
           <li>transposed=false: supports C dimension equal to 0 (when C is 0, the C dimension of input must also be 0). When input is an empty tensor and the empty tensor constraint is satisfied, D, H, and W axes of 0 are supported.</li></ul>
     </td>
     <td>
        Empty tensors are not supported.
     </td>
   </tr>
   <tr>
     <th scope="row">stride constraint</th>
     <td>
        In the 1d, 2d, and 3d transposed=false scenarios, each value should be greater than or equal to 1. In the 1d, 2d, and 3d transposed=true scenarios, strideD should be within the range of [1, 1000000], and strideH and strideW should be within the range of [1, 2147483646].
     </td>
     <td>
        In the 3d transposed=false scenario, strideD should be greater than or equal to 1, and strideH and strideW should be within the range of [1, 63]. In the 1d and 2d transposed=false scenarios, each value should be greater than or equal to 1.
     </td>
     <td>-</td>
   </tr>
   <tr>
     <th scope="row">padding constraint</th>
     <td>
        In the 1d, 2d, and 3d transposed=false scenarios, each value should be greater than or equal to 0. In the 1d, 2d, and 3d transposed=true scenarios, paddingD should be within the range of [0, 1000000], and paddingH and paddingW should be within the range of [0, 2147483646].
     </td>
     <td>
        In the 3d transposed=false scenario, paddingD should be greater than or equal to 0, and paddingH and paddingW should be within the range of [0, 255]. In the 1d and 2d transposed=false scenarios, each value should be within the range of [0, 255].
     </td>
     <td>-</td>
   </tr>
   <tr>
     <th scope="row">dilation constraint</th>
     <td>
        In the 1d, 2d, and 3d transposed=false scenarios, each value should be greater than or equal to 1. In the 1d, 2d, and 3d transposed=true scenarios, dilationD should be within the range of [1, 1000000], and dilationH and dilationW should be within the range of [1, 2147483646].
     </td>
     <td>
        In the 1d, 2d, and 3d transposed=false scenarios, each value should be within the range of [1, 255].
     </td>
     <td>-</td>
   </tr>
   <tr>
     <th scope="row">dtype constraint</th>
     <td>        The data types support HIFLOAT8 and FLOAT8_E4M3FN only when transposed=true and outputMask[0]=true.
     </td>
     <td>
        HIFLOAT8 and FLOAT8_E4M3FN are not supported.
     </td>
     <td>
        BFLOAT16, HIFLOAT8, and FLOAT8_E4M3FN are not supported.
     </td>
   </tr>
   <tr>
     <th scope="row">cubeMathType description</th>
     <td colspan="2">
        <ul><li>Enumeration value 0: no constraint currently.</li>
        <li>Enumeration value 1: when the input is FLOAT, convert to HFLOAT32 for computation. When the input is another data type, no processing is performed.</li>
        <li>Enumeration value 2: when the input is FLOAT or BFLOAT16, convert to FLOAT16 for computation, and the output data type remains unchanged.</li>
        <li>Enumeration value 3: when the input is FLOAT, convert to HFLOAT32 for computation. When the input is another data type, no processing is performed.</li>
        </ul>
     </td>
     <td>
        <ul><li>Enumeration value 0: when the input is FLOAT, the Cube computation unit does not support it currently, and an error is reported when 0 is selected.</li>
        <li>Enumeration value 1: when the input is FLOAT, convert to FLOAT16 for computation. When the input is another data type, no processing is performed.</li>
        <li>Enumeration value 2: no constraint currently.</li>
        <li>Enumeration value 3: when the input is FLOAT, the Cube computation unit does not support it currently.</li>
        </ul>
     </td>
   </tr>
   <tr>
     <th scope="row">Other constraints</th>
     <td>        <ul>
        <li>The computation behavior of the gradients in the padding area depends on the input shape. Depending on the operator optimization strategy, the gradients in the padding area may be directly set to 0.</li>
        <li>For 3D transposed=false scenarios, when the D, H, and W dimensions of weight are all 1, strideD, strideH, and strideW must be 1, and paddingD, paddingH, and paddingW must be 0.</li>
        </ul>
     </td>
     <td>-</td>
     <td>
        Currently, only 1D and 2D convolution backward propagation is supported. 3D convolution backward propagation is not supported currently.
     </td>
   </tr>
   </tbody>
  </table>

  - Formula 1:
    $$
        (input_{dim} + pad_{dim} \times 2) \ge ((weight_{dim}  - 1) \times dilation_{dim} + 1)
    $$

- For the 2D transposed=false scenario, when outputMask[1]=true and the promoted data type of gradOutput, input, and weight is FLOAT32, the H and W dimensions of weight and dilation must be in the range of [1,254]. When either value is greater than or equal to 255, the first-stage API returns ACLNN_ERR_PARAM_INVALID (161002).

Due to hardware resource limits, the operator may fail for some parameter value combinations. Analyze and troubleshoot the problem based on the log information. If the problem cannot be resolved, visit [here](https://www.hiascend.com/support) to obtain technical support.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_convolution_backward.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define CHECK_FREE_RET(cond, return_expr)        \
    do {                                         \
        if (!(cond)) {                           \
            Finalize(deviceId, stream); \
            return_expr;                         \
        }                                        \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream *stream)
{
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
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **DeviceAddr,
                    aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate device memory
    auto ret = aclrtMalloc(DeviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host-side data to device memory
    ret = aclrtMemcpy(*DeviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of the contiguous tensor
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create aclTensor
    if (shape.size() == 4) {
        *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_NCHW,
                                  shape.data(), shape.size(), *DeviceAddr);
    } else {
        *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                                  shape.data(), shape.size(), *DeviceAddr);
    }

    return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

int aclnnConvolutionBackwardTest(int32_t deviceId, aclrtStream &stream)
{
    // 1. Initialize
    auto ret = Init(deviceId, &stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. Construct the input and output, which need to be custom-constructed according to the API
    std::vector<int64_t> gradOutputShape = {2, 2, 7, 7};
    std::vector<int64_t> inputShape = {2, 2, 7, 7};
    std::vector<int64_t> weightShape = {2, 2, 1, 1};
    std::vector<int64_t> biasSize = {2};
    std::vector<int64_t> stride = {1, 1};
    std::vector<int64_t> padding = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    bool transposed = false;
    std::vector<int64_t> outputPadding = {0, 0};
    int groups = 1;
    bool outputMask[3] = {true, true, true};
    int8_t cubeMathType = 1;

    std::vector<int64_t> gradInputShape = {2, 2, 7, 7};
    std::vector<int64_t> gradWeightShape = {2, 2, 1, 1};
    std::vector<int64_t> gradBiasShape = {2};

    // Create gradOutput aclTensor
    std::vector<float> gradOutputData(GetShapeSize(gradOutputShape), 1);
    aclTensor *gradOutput = nullptr;
    void *gradOutputDeviceAddr = nullptr;
    ret = CreateAclTensor(gradOutputData, gradOutputShape, &gradOutputDeviceAddr, aclDataType::ACL_FLOAT, &gradOutput);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> gradOutputTensorPtr(gradOutput, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void *)> gradOutputDeviceAddrPtr(gradOutputDeviceAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // Create input aclTensor
    std::vector<float> inputData(GetShapeSize(inputShape), 1);
    aclTensor *input = nullptr;
    void *inputDeviceAddr = nullptr;
    ret = CreateAclTensor(inputData, inputShape, &inputDeviceAddr, aclDataType::ACL_FLOAT, &input);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> inputTensorPtr(input, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void *)> inputDeviceAddrPtr(inputDeviceAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // Create weight aclTensor
    std::vector<float> weightData(GetShapeSize(weightShape), 1);
    aclTensor *weight = nullptr;
    void *weightDeviceAddr = nullptr;
    ret = CreateAclTensor(weightData, weightShape, &weightDeviceAddr, aclDataType::ACL_FLOAT, &weight);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> weightTensorPtr(weight, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void *)> weightDeviceAddrPtr(weightDeviceAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // Create gradInput aclTensor
    std::vector<float> gradInputData(GetShapeSize(inputShape), 1);
    aclTensor *gradInput = nullptr;
    void *gradInputDeviceAddr = nullptr;
    ret = CreateAclTensor(gradInputData, inputShape, &gradInputDeviceAddr, aclDataType::ACL_FLOAT, &gradInput);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> gradInputTensorPtr(gradInput, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void *)> gradInputDeviceAddrPtr(gradInputDeviceAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // Create gradWeight aclTensor
    std::vector<float> gradWeightData(GetShapeSize(weightShape), 1);
    aclTensor *gradWeight = nullptr;
    void *gradWeightDeviceAddr = nullptr;
    ret = CreateAclTensor(gradWeightData, weightShape, &gradWeightDeviceAddr, aclDataType::ACL_FLOAT, &gradWeight);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> gradWeightTensorPtr(gradWeight, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void *)> gradWeightDeviceAddrPtr(gradWeightDeviceAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // Create gradBias aclTensor
    std::vector<float> gradBiasData(GetShapeSize(biasSize), 1);
    aclTensor *gradBias = nullptr;
    void *gradBiasDeviceAddr = nullptr;
    ret = CreateAclTensor(gradBiasData, biasSize, &gradBiasDeviceAddr, aclDataType::ACL_FLOAT, &gradBias);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> gradBiasTensorPtr(gradBias, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void *)> gradBiasDeviceAddrPtr(gradBiasDeviceAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // Create biasSizes aclIntArray
    aclIntArray *biasSizes = aclCreateIntArray(biasSize.data(), 1);
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> biasSizesPtr(biasSizes, aclDestroyIntArray);
    CHECK_FREE_RET(biasSizes != nullptr, return ACL_ERROR_INTERNAL_ERROR);

    // Create strides aclIntArray
    aclIntArray *strides = aclCreateIntArray(stride.data(), 2);
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> stridesPtr(strides, aclDestroyIntArray);
    CHECK_FREE_RET(strides != nullptr, return ACL_ERROR_INTERNAL_ERROR);

    // Create pads aclIntArray
    aclIntArray *pads = aclCreateIntArray(padding.data(), 2);
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> padsPtr(pads, aclDestroyIntArray);
    CHECK_FREE_RET(pads != nullptr, return ACL_ERROR_INTERNAL_ERROR);

    // Create dilations aclIntArray
    aclIntArray *dilations = aclCreateIntArray(dilation.data(), 2);
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> dilationsPtr(dilations, aclDestroyIntArray);
    CHECK_FREE_RET(dilations != nullptr, return ACL_ERROR_INTERNAL_ERROR);

    // Create outputPads aclIntArray
    aclIntArray *outputPads = aclCreateIntArray(outputPadding.data(), 2);
    std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> outputPadsPtr(outputPads, aclDestroyIntArray);
    CHECK_FREE_RET(outputPads != nullptr, return ACL_ERROR_INTERNAL_ERROR);

    // Create outMask aclBoolArray
    aclBoolArray *outMask = aclCreateBoolArray(outputMask, 3);
    std::unique_ptr<aclBoolArray, aclnnStatus (*)(const aclBoolArray *)> outMaskPtr(outMask, aclDestroyBoolArray);
    CHECK_FREE_RET(outMask != nullptr, return ACL_ERROR_INTERNAL_ERROR);

    // 3. Call the CANN operator library API, which needs to be modified to the specific API name
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor;
    // Call the aclnnConvolutionBackwardGetWorkspaceSize first-phase API
    ret = aclnnConvolutionBackwardGetWorkspaceSize(gradOutput, input, weight, biasSizes, strides, pads, dilations,
                                                   transposed, outputPads, groups, outMask, cubeMathType, gradInput,
                                                   gradWeight, gradBias, &workspaceSize, &executor);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvolutionBackwardGetWorkspaceSize failed. ERROR: %d\n", ret);
                   return ret);
    // Allocate device memory based on the workspaceSize computed by the first-phase API
    void *workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void *)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }
    // Call the aclnnConvolutionBackward second-phase API
    ret = aclnnConvolutionBackward(workspaceAddr, workspaceSize, executor, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvolutionBackward failed. ERROR: %d\n", ret); return ret);
    // 4. (Boilerplate) Synchronously wait for the task execution to finish
    ret = aclrtSynchronizeStream(stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 5. Obtain the output value and copy the result from device memory to the host side, which needs to be modified according to the specific API definition
    auto size = GetShapeSize(gradInputShape);
    std::vector<float> gradInputResult(size, 0);
    ret = aclrtMemcpy(gradInputResult.data(), gradInputResult.size() * sizeof(gradInputResult[0]), gradInputDeviceAddr,
                      size * sizeof(gradInputResult[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
                   return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("gradInputResult[%ld] is: %f\n", i, gradInputResult[i]);
    }

    size = GetShapeSize(gradWeightShape);
    std::vector<float> gradWeightResult(size, 0);
    ret = aclrtMemcpy(gradWeightResult.data(), gradWeightResult.size() * sizeof(gradWeightResult[0]), gradWeightDeviceAddr,
                      size * sizeof(gradWeightResult[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
                   return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("gradWeightResult[%ld] is: %f\n", i, gradWeightResult[i]);
    }

    size = GetShapeSize(gradBiasShape);
    std::vector<float> gradBiasResult(size, 0);
    ret = aclrtMemcpy(gradBiasResult.data(), gradBiasResult.size() * sizeof(gradBiasResult[0]), gradBiasDeviceAddr,
                      size * sizeof(gradBiasResult[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
                   return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("gradBiasResult[%ld] is: %f\n", i, gradBiasResult[i]);
    }
    return ACL_SUCCESS;
}

int main()
{
    // 1. (Boilerplate) Device/stream initialization
    // Fill in deviceId according to your actual device
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclnnConvolutionBackwardTest(deviceId, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvolutionBackwardTest failed. ERROR: %d\n", ret); return ret);

    Finalize(deviceId, stream);
    return 0;
}
```
