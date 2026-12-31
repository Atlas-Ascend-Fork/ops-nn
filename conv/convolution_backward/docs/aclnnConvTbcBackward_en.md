# aclnnConvTbcBackward

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:50:01.815Z pushedAt=2026-11-25T07:56:35.263Z nl=2 -->

## Applicable Products

<!-- npu="960" id14 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id14 -->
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
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Supported
<!-- end id6 -->

## Function

- Description: Implements backward propagation for 1D convolution with input and output dimensions of **T** (time or spatial dimension), **B** (batch), and **C** (channel).

- Formula: Assume that the shape of the forward input $input$ of Conv_tbc is $(T_{\text{in}},B,C_{\text{in}})$, and the output gradient $gradOutput$
  has a shape of $(T_{\text{out}},B,C_{\text{out}})$, the convolution kernel $weight$ has a shape of $(K,C_{\text{in}},C_{\text{out}})$, the bias $bias$
  has a shape of $(C_{\text{out}})$, and the padding for the input during backward propagation is $pad$. The relationship among the above parameters is:

  $$
  T_{out} = T_{in} + 2 \cdot pad - K + 1
  $$

  Convolution backward propagation requires computing the gradients with respect to the convolution forward input tensor $x$ (corresponding to the input parameter in the function prototype), the convolution kernel weight tensor $w$
  (corresponding to the weight parameter in the function prototype), and the bias $b$ (corresponding to the bias parameter in the function prototype).

    - For the gradient of $x$, $\frac{\partial L}{\partial x}$ (corresponding to the gradInput parameter in the function prototype):

      $$
      \frac{\partial L}{\partial x_{t,b,c_{in}}} =
      \sum_{k=0}^{K-1} \sum_{c_{out}=0}^{C_{out}-1}
      \frac{\partial L}{\partial y_{t-k+pad,b,c_{out}}} \cdot w_{k,c_{in},c_{out}}
      $$

    - For the gradient of $w$, $\frac{\partial L}{\partial w}$ (corresponding to the gradWeight parameter in the function prototype):

      $$
      \frac{\partial L}{\partial w_{k,c_{in},c_{out}}} =
      \sum_{b=0}^{B-1} \sum_{t=0}^{T_{out}-1}
      x_{t+k-pad,b,c_{in}} \cdot \frac{\partial L}{\partial y_{t,b,c_{out}}}
      $$
      where $x_{t+k-pad,b,c_{in}}$ is treated as 0 when $t+k-pad$ exceeds the valid range of the input tensor.

    - For the gradient of $b$, $\frac{\partial L}{\partial b}$ (corresponding to the gradBias parameter in the function prototype):

      $$
      \frac{\partial L}{\partial b_{c_{out}}} =
      \sum_{b=0}^{B-1}\sum_{t=0}^{T_{\text{out}}-1} \frac{\partial L}{\partial y_{t,b,c_{out}}}
      $$

      where $T$ represents the time or spatial dimension, $B$ represents the batch size, $C_{\text{in}}$ and $C_{\text{out}}$ represent the input and output channel counts respectively, $K$ represents the convolution kernel size, $L$
      represents the loss function, and $\frac{\partial L}{\partial y}$ represents the gradient of the loss function $L$ with respect to the output tensor $y$ (corresponding to the self parameter in the Function Prototype). $t$, $b$, $k$, $c_{\text{in}}$, and $c_{\text{out}}$
      are the indices on the corresponding dimensions. When an index exceeds the valid range of the output tensor, the gradient is treated as 0.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnConvTbcBackwardGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation flow, and then call the "aclnnConvTbcBackward" API to execute the computation.

```cpp
aclnnStatus aclnnConvTbcBackwardGetWorkspaceSize(
    const aclTensor *self,
    const aclTensor *input,
    const aclTensor *weight,
    const aclTensor *bias,
    int64_t          pad,
    int8_t           cubeMathType,
    aclTensor       *gradInput,
    aclTensor       *gradWeight,
    aclTensor       *gradBias,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnConvTbcBackward(
    void                *workspace,
    uint64_t             workspaceSize,
    aclOpExecutor       *executor,
    const aclrtStream    stream)
```

## aclnnConvTbcBackwardGetWorkspaceSize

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
    </tr>
    </thead>
    <tbody>
    <tr>
     <td>self</td>
     <td>Input</td>
     <td>The gradient of the loss function L with respect to the output tensor y in the formula, representing the input of the convolution backward.</td>
     <td>
       <ul><li>Supports null Tensor.</li><li>Shape is (T<sub>out</sub>,B,C<sub>out</sub>).</li><li>The data type and the data type of weight must satisfy the data type deduction rule (see <a href="../../../docs/en/context/deduction_relationship.md">Deduction Relationship</a>).</li></ul>
     </td>
     <td>FLOAT, FLOAT16, BFLOAT16</td>
     <td>ND, NCL</td>
     <td>3</td>
     <td>√</td>
    </tr>
    <tr>
     <td>input</td>
     <td>Input</td>
     <td>x in the formula, representing the convolution forward input.</td>
     <td>
       <ul>
        <li>Supports null Tensor.</li>
        <li>Shape is (T<sub>in</sub>,B,C<sub>in</sub>).</li>
        <li>The data type and the data type of weight must satisfy the data type deduction rule (see <a href="../../../docs/en/context/deduction_relationship.md">Deduction Relationship</a>).</li></ul>
     </td>
     <td>FLOAT, FLOAT16, BFLOAT16</td>
     <td>ND, NCL</td>
     <td>3</td>
     <td>√</td>
    </tr>
    <tr>
     <td>weight</td>
     <td>Input</td>
     <td>w in the formula, representing the convolution weight.</td>
     <td>
       <ul>
        <li>Supports null Tensor.</li>
        <li>Shape is (K,C<sub>in</sub>,C<sub>out</sub>).</li>
        <li>The data type and the data types of input and self must satisfy the data type deduction rule (see <a href="../../../docs/en/context/deduction_relationship.md">Deduction Relationship</a>).</li>
      </ul>
     </td>
     <td>FLOAT, FLOAT16, BFLOAT16</td>
     <td>ND, NCL</td>
     <td>3</td>
     <td>√</td>
    </tr>
    <tr>
     <td>bias</td>
     <td>Input</td>
     <td>b in the formula, representing the convolution bias.</td>
     <td>
       <ul>
        <li>Shape is (C<sub>out</sub>).</li>
        <li>One-dimensional and equal to the third dimension of weight; supports empty tensors. A null pointer is not allowed.</li>
        <li>The data type must be within the supported range and does not need to be the same as self or weight; bias is used only for shape deduction, and its value does not participate in gradient computation.</li></ul>
     </td>
     <td>FLOAT, FLOAT16, BFLOAT16</td>
     <td>ND</td>
     <td>1</td>
     <td>√</td>
    </tr>
    <tr>
     <td>pad</td>
     <td>Input</td>
     <td>The number of padding elements on the left and right of the T dimension of the input during backward propagation.</td>
     <td>
       <ul>
        <li>The size must be greater than or equal to 0. Only this lower limit is validated; 2147483647 is a recommended upper limit, not a mandatory constraint.</li>
        <li>When used together with the forward API aclnnConvTbc, pad must be the same as that of the forward API, whose value range is [0, 255].</li>
       </ul>
     </td>
     <td>INT64</td>
     <td>-</td>
     <td>-</td>
     <td>-</td>
    </tr>
    <tr>
     <td>cubeMathType</td>
     <td>Input</td>
     <td>Used to determine which computation logic the Cube unit should use for the operation. The value must be in the range of 0-3.</td>
     <td>
       The supported enumeration values are as follows:
       <ul>
       <li>0: KEEP_DTYPE, perform computation while maintaining the input data type.</li>
       <li>1: ALLOW_FP32_DOWN_PRECISION, allow the input data to be computed with reduced precision.</li>
       <li>2: USE_FP16, allow conversion to the FLOAT16 data type for computation. When the input data type is FLOAT or BFLOAT16, convert to FLOAT16 for computation.</li>
       <!-- npu="910" id15 -->
       <li>2: In the USE_FP16 scenario, BFLOAT16 input is not supported on Atlas training series products.</li>
       <!-- end id15 -->
       <li>3: USE_HF32, allow conversion to the HFLOAT32 data type for computation. When the input is FLOAT16, FLOAT16 is still used for computation.</li>
       </ul>
     </td>
     <td>INT8</td>
     <td>-</td>
     <td>-</td>
     <td>-</td>
    </tr>
    <tr>
     <td>gradInput</td>
     <td>Output</td>
     <td>The gradient of the loss function L with respect to the input tensor x in the formula.</td>
     <td>
       <ul>
        <li>Supports null Tensor.</li>
        <li>The data type must be within the supported range. When non-null, it must be the same type as input.</li>
        <li>Shape is (T<sub>in</sub>,B,C<sub>in</sub>).</li></ul>
     </td>
     <td>FLOAT, FLOAT16, BFLOAT16</td>
     <td>ND, NCL</td>
     <td>3</td>
     <td>√</td>
    </tr>
    <tr>
     <td>gradWeight</td>
     <td>Output</td>
     <td>The gradient of the loss function L with respect to the convolution kernel weight tensor w.</td>
     <td>
       <ul><li>Supports null Tensor.</li>
       <li>The data type must be within the supported range. When non-null, it must be the same type as weight.</li>
       <li>Shape is (K,C<sub>in</sub>,C<sub>out</sub>).</li></ul>
     </td>
     <td>FLOAT, FLOAT16, BFLOAT16</td>
     <td>ND, NCL</td>
     <td>3</td>
     <td>√</td>
    </tr>
    <tr>
     <td>gradBias</td>
     <td>Output</td>
     <td>The gradient of the loss function L with respect to the bias b.</td>
     <td>
      <ul><li>Supports null Tensor.</li>
      <li>The data type must be within the supported range. For specific constraints, see the following.</li>
      <li>Shape is (C<sub>out</sub>).</li></ul>
    </td>
     <td>FLOAT, FLOAT16, BFLOAT16</td>
     <td>ND</td>
     <td>1</td>
     <td>√</td>
    </tr>
    <tr>
     <td>workspaceSize</td>
     <td>Output</td>
     <td>Returns the workspace size to be allocated on the Device side.</td>
     <td>-</td>
     <td>-</td>
     <td>-</td>
     <td>-</td>
     <td>-</td>
    </tr>
    <tr>
     <td>executor</td>
     <td>Output</td>
     <td>Returns the operator executor, which contains the operator computation flow.</td>
     <td>-</td>
     <td>-</td>
     <td>-</td>
     <td>-</td>
     <td>-</td>
    </tr>
    </tbody>
  </table>

  <!-- npu="950,960" id12 -->
  - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>:
    - When non-null, the gradBias data type must be consistent with self.
  <!-- end id12 -->
  <!-- npu="A3,910b,910" id13 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>, and <term>Atlas training products</term>:
    - When non-null, the gradBias data type must be within the supported range and may differ from self.
  <!-- end id13 -->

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
       <th>Return Code</th>
       <th>Code Value</th>
       <th>Description</th>
     </tr>
    </thead>
    <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed-in pointer-type input parameter is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="10">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="10">161002</td>
      <td>The data type and data format of self, input, weight, bias, gradInput, gradWeight, or gradBias are outside the supported range.</td>
    </tr>
    <tr>
      <td>In the non-null Tensor scenario, the data type of gradInput or gradWeight is inconsistent with the corresponding input, or the data type of gradBias does not satisfy the constraint.</td>
    </tr>
    <tr>
      <td>The shape of gradInput, gradWeight, or gradBias does not satisfy the infershape result.</td>
    </tr>
    <tr>
      <td>The dim of gradInput or gradWeight is not 3, or the dim of gradBias is not 1.</td>
    </tr>
    <tr>
      <td>The dim of self, input, or weight is not 3.</td>
    </tr>
    <tr>
      <td>The dim of bias is not 1.</td>
    </tr>
    <tr>
      <td>The third dimension value of input is not equal to the second dimension value of weight.</td>
    </tr>
    <tr>
      <td>The dimension value of bias is not equal to the third dimension value of weight.</td>
    </tr>
    <tr>
      <td>pad is less than 0.</td>
    </tr>
    <tr>
      <td>The value of cubeMathType is not in the range of 0-3.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_NULLPTR</td>
      <td>561103</td>
      <td>Internal API validation error, usually caused by the input data or attribute specifications being outside the supported range.</td>
      </tr>
      </tbody>
  </table>

## aclnnConvTbcBackward

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1400px"><colgroup>
       <col style="width:100px">
       <col style="width:100px">
       <col style="width:950px">
       </colgroup>
    <thead>
     <tr>
       <th>Parameter</th>
       <th>Input/Output</th>
       <th>Description</th>
     </tr>
    </thead>
    <tbody>
     <tr>
       <td>workspace</td>
       <td>Input</td>
       <td>The workspace memory address allocated on the Device side.</td>
     </tr>
     <tr>
       <td>workspaceSize</td>
       <td>Input</td>
       <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnConvTbcBackwardGetWorkspaceSize.</td>
     </tr>
     <tr>
       <td>executor</td>
       <td>Input</td>
       <td>Operator executor, which contains the operator computation flow.</td>
     </tr>
     <tr>
       <td>stream</td>
       <td>Input</td>
       <td>The Stream that specifies the task to be executed.</td>
     </tr>
    </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation

  <!-- npu="A3,910b,910" id7 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>, and <term>Atlas training products</term>: aclnnConvTbcBackward defaults to a non-deterministic implementation. Deterministic computation can be enabled through aclrtSetSysParamOpt.
  <!-- end id7 -->
  <!-- npu="950,960" id8 -->
  - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: aclnnConvTbcBackward defaults to a deterministic implementation.
  <!-- end id8 -->

<table style="undefined;table-layout: fixed; width: 1400px"><colgroup>
  <col style="width: 150px">
  <col style="width: 440px">
  <col style="width: 410px">
  <col style="width: 400px">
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
     <!-- npu="910" id11 -->
     <th><term>Atlas training products</term></th>
    <!-- end id11 -->
   </tr>
   </thead>
   <tbody>
   <tr>
     <th scope="row">self constraint</th>
     <td>
      <ul>
        <li>Supports null Tensor.</li>
        <li>T<sub>out</sub>, B, and C<sub>out</sub> must all be greater than or equal to 0.</li>
        <li>When non-null, must satisfy T<sub>out</sub> = T<sub>in</sub> + 2 × pad - K + 1, and B and C<sub>out</sub> of self must be consistent with B of input and C<sub>out</sub> of weight respectively.</li>
      </ul>
     </td>
     <td colspan="2">
        <ul>
          <li>Supports null Tensor.</li>
          <li>T<sub>out</sub>, B, and C<sub>out</sub> must all be greater than or equal to 0.</li>
          <li>When non-null, must satisfy T<sub>out</sub> = T<sub>in</sub> + 2 × pad - K + 1, and B and C<sub>out</sub> of self must be consistent with B of input and C<sub>out</sub> of weight respectively.</li>
        </ul>
     </td>
   </tr>
   <tr>
     <th scope="row">input constraint</th>
     <td>
      <ul>
        <li>Supports null Tensor.</li>
        <li>T<sub>in</sub>, B, and C<sub>in</sub> must all be greater than or equal to 0.</li>
        <li>C<sub>in</sub> must be equal to the second dimension of weight.</li>
      </ul>
      </td>
     <td>
        <ul>
          <li>Supports null Tensor.</li>
          <li>T<sub>in</sub>, B, and C<sub>in</sub> must all be greater than or equal to 0.</li>
          <li>C<sub>in</sub> must be equal to the second dimension of weight.</li>
          <li>The input data type does not support HIFLOAT8.</li>
        </ul>
     </td>
     <td>
        <ul>
          <li>Supports null Tensor.</li>
          <li>T<sub>in</sub>, B, and C<sub>in</sub> must all be greater than or equal to 0.</li>
          <li>C<sub>in</sub> must be equal to the second dimension of weight.</li>
          <li>The input data type does not support BFLOAT16 or HIFLOAT8.</li>
        </ul>
     </td>
   </tr>
   <tr>
     <th scope="row">weight constraint</th>
     <td>
        <ul>
          <li>Supports null Tensor.</li>
          <li>K, C<sub>in</sub>, and C<sub>out</sub> must all be greater than or equal to 0. The value 0 is used only in the empty tensor scenario; when weight is not an empty tensor, each dimension must be greater than or equal to 1.</li>
          <li>C<sub>in</sub> must be equal to the third dimension of input, and C<sub>out</sub> must be equal to the last dimension of bias and self.</li>
        </ul>
     </td>
     <td>
        <ul>
          <li>Supports null Tensor.</li>
          <li>K, C<sub>in</sub>, and C<sub>out</sub> must all be greater than or equal to 0. The value 0 is used only in the empty tensor scenario; when weight is not an empty tensor, each dimension must be greater than or equal to 1.</li>
          <li>C<sub>in</sub> must be equal to the third dimension of input, and C<sub>out</sub> must be equal to the last dimension of bias and self.</li>
          <li>The weight data type does not support HIFLOAT8.</li>
        </ul>
     </td>
     <td>
        <ul>
          <li>Supports null Tensor.</li>
          <li>K, C<sub>in</sub>, and C<sub>out</sub> must all be greater than or equal to 0. The value 0 is used only in the empty tensor scenario; when weight is not an empty tensor, each dimension must be greater than or equal to 1.</li>
          <li>C<sub>in</sub> must be equal to the third dimension of input, and C<sub>out</sub> must be equal to the last dimension of bias and self.</li>
          <li>The weight data type does not support BFLOAT16 or HIFLOAT8.</li>
        </ul>
     </td>
   </tr>
   <tr>
     <th scope="row">dtype constraint</th>
     <td>
        HIFLOAT8 and FLOAT8_E4M3FN are not supported.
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
     <td>
        <ul>
        <li>Enumeration value 0: Perform computation while maintaining the input data type.</li>
        <li>Enumeration value 1: When the input is FLOAT, convert to HFLOAT32 for computation. When the input is another data type, no processing is performed.</li>
        <li>Enumeration value 2: When the input is FLOAT or BFLOAT16, convert to FLOAT16 for computation, and the output data type remains unchanged.</li>
        <li>Enumeration value 3: When the input is FLOAT, convert to HFLOAT32 for computation. When the input is another data type, no processing is performed.</li>
        </ul>
     </td>
     <td>
        <ul><li>Enumeration value 0: Perform computation while maintaining the input data type.</li>
        <li>Enumeration value 1: When the input is FLOAT, convert to HFLOAT32 for computation. When the input is another data type, no processing is performed.</li>
        <li>Enumeration value 2: When the input is FLOAT or BFLOAT16, convert to FLOAT16 for computation, and the output data type remains unchanged.</li>
        <li>Enumeration value 3: When the input is FLOAT, convert to HFLOAT32 for computation. FLOAT16 or BFLOAT16 input does not undergo HF32 conversion.</li>
        <li>The above precision conversion applies to the convolution Cube implementation. When the internal implementation switches to MatMul due to shape or resource constraints, computation follows the data type rule of the matrix multiplication path. For example, when cubeMathType is 2, BFLOAT16 input is not converted. When switching to the Vector computation path, FP16 or HF32 conversion is not performed, and computation follows the input data type.</li>
        </ul>
     </td>
     <td>
        <ul><li>Enumeration value 0: When the input is FLOAT, the Cube computation unit does not support it, and an error is reported when 0 is selected.</li>
        <li>Enumeration value 1: When the input is FLOAT, convert to FLOAT16 for computation. When the input is another data type, no processing is performed.</li>
        <li>Enumeration value 2: When the input is BFLOAT16, this option is not supported.</li>
        <li>Enumeration value 3: Not supported for now.</li>
        </ul>
     </td>
   </tr>
   <tr>
     <th scope="row">Empty Tensor semantics</th>
     <td colspan="3">
        <ul><li>When any of self, input, weight, or bias is an empty Tensor, the empty Tensor branch is used: gradInput and gradWeight are filled with 0s; gradBias is the sum of self along the T and B dimensions according to the bias gradient formula when self is non-null, and is filled with 0s when self is an empty Tensor. If an output parameter is an empty Tensor, no data is written.</li></ul>
     </td>
   </tr>
   <tr>
     <th scope="row">Other constraints</th>
     <td>
        <ul><li>The computation behavior of the gradient in the padding region depends on the input shape. In some scenarios, the gradient in the padding region is directly set to 0 without computation.</li>
        <li>The API does not guarantee a specific trigger condition for this behavior, and callers should not rely on the values of the gradient in the padding region.</li></ul>
     </td>
     <td>-</td>
     <td>-</td>
   </tr>
   </tbody>
</table>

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
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr,
                    aclDataType dataType, aclTensor **tensor)
{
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
    if (shape.size() == 4) {
        *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_NCHW,
                                  shape.data(), shape.size(), *deviceAddr);
    } else {
        *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                                  shape.data(), shape.size(), *deviceAddr);
    }

    return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

int aclnnConvTbcBackwardTest(int32_t deviceId, aclrtStream &stream)
{
    // 1. Initialization
    auto ret = Init(deviceId, &stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. Construct the input and output. Custom construction is required based on the API.
    std::vector<int64_t> selfShape = {5, 1, 2};
    std::vector<int64_t> inputShape = {5, 1, 2};
    std::vector<int64_t> weightShape = {1, 2, 2};
    std::vector<int64_t> biasShape = {2};
    const int64_t pad = 0;
    int8_t cubeMathType = 1;

    std::vector<int64_t> gradInputShape = {5, 1, 2};
    std::vector<int64_t> gradWeightShape = {1, 2, 2};
    std::vector<int64_t> gradBiasShape = {2};

    // Create the self aclTensor
    std::vector<float> selfData(GetShapeSize(selfShape), 1);
    aclTensor *self = nullptr;
    void *selfdeviceAddr = nullptr;
    ret = CreateAclTensor(selfData, selfShape, &selfdeviceAddr, aclDataType::ACL_FLOAT, &self);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> selfTensorPtr(self, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void *)> selfdeviceAddrPtr(selfdeviceAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // Create the input aclTensor
    std::vector<float> inputData(GetShapeSize(inputShape), 1);
    aclTensor *input = nullptr;
    void *inputdeviceAddr = nullptr;
    ret = CreateAclTensor(inputData, inputShape, &inputdeviceAddr, aclDataType::ACL_FLOAT, &input);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> inputTensorPtr(input, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void *)> inputDeviceAddrPtr(inputdeviceAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // Create the weight aclTensor
    std::vector<float> weightData(GetShapeSize(weightShape), 1);
    aclTensor *weight = nullptr;
    void *weightDeviceAddr = nullptr;
    ret = CreateAclTensor(weightData, weightShape, &weightDeviceAddr, aclDataType::ACL_FLOAT, &weight);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> weightTensorPtr(weight, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void *)> weightDeviceAddrPtr(weightDeviceAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // Create the bias aclTensor
    std::vector<float> biasData(GetShapeSize(biasShape), 1);
    aclTensor *bias = nullptr;
    void *biasDeviceAddr = nullptr;
    ret = CreateAclTensor(biasData, biasShape, &biasDeviceAddr, aclDataType::ACL_FLOAT, &bias);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> biasTensorPtr(bias, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void *)> biasDeviceAddrPtr(biasDeviceAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // Create the gradInput aclTensor
    std::vector<float> gradInputData(GetShapeSize(inputShape), 1);
    aclTensor *gradInput = nullptr;
    void *gradInputDeviceAddr = nullptr;
    ret = CreateAclTensor(gradInputData, inputShape, &gradInputDeviceAddr, aclDataType::ACL_FLOAT, &gradInput);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> gradInputTensorPtr(gradInput, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void *)> gradInputDeviceAddrPtr(gradInputDeviceAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // Create the gradWeight aclTensor
    std::vector<float> gradWeightData(GetShapeSize(weightShape), 1);
    aclTensor *gradWeight = nullptr;
    void *gradWeightDeviceAddr = nullptr;
    ret = CreateAclTensor(gradWeightData, weightShape, &gradWeightDeviceAddr, aclDataType::ACL_FLOAT, &gradWeight);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> gradWeightTensorPtr(gradWeight, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void *)> gradWeightDeviceAddrPtr(gradWeightDeviceAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // Create the gradBias aclTensor
    std::vector<float> gradBiasData(GetShapeSize(gradBiasShape), 1);
    aclTensor *gradBias = nullptr;
    void *gradBiasDeviceAddr = nullptr;
    ret = CreateAclTensor(gradBiasData, gradBiasShape, &gradBiasDeviceAddr, aclDataType::ACL_FLOAT, &gradBias);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> gradBiasTensorPtr(gradBias, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void *)> gradBiasDeviceAddrPtr(gradBiasDeviceAddr, aclrtFree);
    CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // 3. Call the CANN operator library API. Modify it to the specific API name.
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor;
    // Call the first-phase API of aclnnConvTbcBackward
    ret = aclnnConvTbcBackwardGetWorkspaceSize(self, input, weight, bias, pad, cubeMathType, gradInput, gradWeight,
                                               gradBias, &workspaceSize, &executor);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvTbcBackwardGetWorkspaceSize failed. ERROR: %d\n", ret);
                   return ret);
    // Allocate device memory based on the workspaceSize computed by the first-phase API
    void *workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void *)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }
    // Call the second-phase API of aclnnConvTbcBackward
    ret = aclnnConvTbcBackward(workspaceAddr, workspaceSize, executor, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvTbcBackward failed. ERROR: %d\n", ret); return ret);
    // 4. (Boilerplate) Synchronously wait for the task execution to finish
    ret = aclrtSynchronizeStream(stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 5. Obtain the output value and copy the result from the device-side memory to the host side. Modify it based on the specific API definition.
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
    // Fill in the deviceId based on your actual device
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclnnConvTbcBackwardTest(deviceId, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvTbcBackwardTest failed. ERROR: %d\n", ret); return ret);

    Finalize(deviceId, stream);
    return 0;
}
```
