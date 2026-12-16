# ClippedSwiglu

English | [简体中文](./README.md)

## Applicable Products

| Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>     |     ×    |
|  <term>Atlas training products</term>    |     ×    |

## Function

- Description: the Swish gated linear unit activation function with clipping, which implements the SwiGLU computation of x. Compared with the SwiGLU operator, this operator adds some input parameters: group_index, alpha, limit, bias, interleaved, and clamp_mode. These parameters support the variant SwiGLU used by the GPT-OSS model, the grouped scenario used by MoE models, and the scenario where some new models need to move the clamp operation to a later stage.

- Computation process:

  For a given input tensor x whose dimensions are [a,b,c,d,e,f,g...], the ClippedSwiglu operator performs the following computation:

  1. Merge the axes of x based on the input parameter dim. After the merge, the dimensions are [pre,cut,after]. The cut axis is the axis to be split into two tensors after the merge, and the split method is front-back splitting or odd-even splitting. pre and after can be 1. For example, when dim is 3, the dimensions of x after the merge are [a*b*c,d,e*f*g*...]. In addition, because the elements of the after axis are stored contiguously and the computation is element-wise, the cut axis and the after axis are merged, so the dimensions of x become [pre,cut].

  2. Filter the pre axis of x based on the input parameter group_index. The formulas are as follows:

     $$
     sum = \text{Sum}(group\_index)
     $$

     $$
     x = x[ : sum, : ]
     $$

     Here sum is the sum of all elements of group_index. When group_index is not provided, this step is skipped.

  1. Split x based on the input parameter interleaved. The formulas are as follows:

     When interleaved is true, it indicates odd-even splitting:

     $$
     A = x[ : , : : 2]
     $$

     $$
     B = x[ : , 1 : : 2]
     $$

     When interleaved is false, it indicates front-back splitting:

     $$
     h = x.shape[1] // 2
     $$

     $$
     A = x[ : , : h]
     $$

     $$
     B = x[ : , h : ]
     $$

  1. Perform the variant SwiGLU computation based on the input parameters alpha, limit, bias, and clamp_mode. The formulas are as follows:

     When clamp_mode is 0, the clamp operation is performed before silu:

     $$
     A = A.clamp(min=None, max=limit)
     $$

     $$
     B = B.clamp(min=-limit, max=limit)
     $$

     $$
     y\_glu = A * sigmoid(alpha * A)
     $$

     $$
     y = y\_glu * (B + bias)
     $$

     When clamp_mode is 1, the clamp operation is performed after silu:

     $$
     y\_glu = A * sigmoid(A)
     $$

     $$
     y\_glu = y\_glu.clamp(min=None, max=limit)
     $$

     $$
     B = B.clamp(min=-limit, max=limit)
     $$

     $$
     y = y\_glu * B
     $$

  1. Reshape the output tensor y so that its number of dimensions is the same as the number of dimensions of x before the axis merge. The size on the dim axis is half of that of x, and the other dimensions are the same as x.

## Parameters

<table style="table-layout: fixed; width: 910px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
  <col style="width: 200px">
  <col style="width: 170px">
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
      <td>Input x in the formula. Its rank must be between 1 and 8, and the size along the dim axis must be even.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>group_index</td>
      <td>Optional input</td>
      <td>Input group_index in the formula. It must be a 1D tensor. Each element must be an integer greater than or equal to 0, the sum of all elements must be greater than 0, and the sum must be less than or equal to the product of all dimensions before the dim axis in the shape of x (that is, the total number of rows). When dim=0, there is no dimension before the dim axis, the product is regarded as 1, and the sum of all elements must be greater than 0 and less than or equal to 1. The number of supported groups is determined by the UB space size.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>Optional attribute</td>
      <td>Input dim in the formula, indicating the dimension index for merging and splitting x. The value range is [-x.dim(), x.dim()-1]. The default value is -1.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>Optional attribute</td>
      <td>Input alpha in the formula, indicating the parameter used by the variant SwiGLU. The default value is 1.702.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>limit</td>
      <td>Optional attribute</td>
      <td>Input limit in the formula, indicating the threshold used by the variant SwiGLU. It must be greater than 0. The default value is 7.0.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>bias</td>
      <td>Optional attribute</td>
      <td>Input bias in the formula, indicating the bias parameter used by the variant SwiGLU. The default value is 1.0.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>interleaved</td>
      <td>Optional attribute</td>
      <td>Input interleaved in the formula. Setting it to true indicates odd-even splitting of x, and setting it to false indicates front-back splitting of x. The default value is true.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>clamp_mode</td>
      <td>Optional attribute</td>
      <td>Input clamp_mode in the formula. Setting it to 1 moves the clamp operation of A to after the silu activation, that is, clamps the result of silu(A); setting it to 0 means the clamp operation of A is performed before the silu activation. The default value is 0.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output y in the formula. The number of dimensions must be the same as the input x. It is half of x on the dimension corresponding to the input parameter dim and the same as x on the other dimensions.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>:
  - `x` and `y` cannot be empty. If provided, `group_index` must contain between 1 and 8192 elements.
  - In GE graph mode, an unknown dimension is represented by `-1` in both the input and the corresponding output dimension. If the input rank is unknown, both shapes are `[-2]`. At execution time, the actual shape must meet the constraints in the parameter table.
- <term>Atlas A2 products</term> and <term>Atlas A3 products</term>:
  - `x` and `y` can be empty.
  - When the attribute `clamp_mode` is an invalid value, the computation logic is the same as clamp_mode=0.

## Constraints

- The operator leaves its inputs unchanged. The output `y` must not overlap `x` or `group_index` in memory.
- Intermediate computations use FLOAT32. The output has the same data type as `x`. Use finite inputs; infinite or NaN inputs are not guaranteed to produce finite results.

## Invocation Description

| Invocation method | Sample code | Description |
| --- | --- | --- |
| aclnn API | [test_aclnn_clipped_swiglu](./examples/test_aclnn_clipped_swiglu.cpp) | Call [aclnnClippedSwiglu](./docs/aclnnClippedSwiglu_en.md). |
| aclnn API | [test_aclnn_clipped_swiglu_v2](./examples/test_aclnn_clipped_swiglu_v2.cpp) | Call [aclnnClippedSwigluV2](./docs/aclnnClippedSwigluV2_en.md). |
| GE graph mode | - | Build a graph using the [operator IR](./op_graph/clipped_swiglu_proto.h). |
| PyTorch API | [Single-operator and graph mode examples](./docs/torchapi_clipped_swiglu_en.md#example) | Call [clipped_swiglu](./docs/torchapi_clipped_swiglu_en.md). |
