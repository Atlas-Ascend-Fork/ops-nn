# SoftmaxGradExt

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :---- | :----: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function

- Operator function: Fused extension operator for Softmax backward propagation. It takes the upstream gradient `grad`, the forward Softmax output `x1`, and the scaling factor `x2` as inputs, reduces along the specified axis, and computes the input gradient `y`.
- Calculation formula:

  $$
  S = \operatorname{reduce\_sum}(\text{grad} \cdot x1,\ \text{axes},\ \text{keep\_dims})
  $$

  $$
  y = (\text{grad} \cdot x1 - x1 \cdot S) \cdot x2
  $$

  Here `reduce_sum` denotes summation along the axis specified by `axes`, and `keep_dims` controls whether the reduced dimension is retained.

## Parameters

<table style="table-layout: fixed; width: 1200px">
  <colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 500px">
    <col style="width: 300px">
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
      <td>grad</td>
      <td>Input</td>
      <td>Upstream gradient of backward propagation, corresponding to grad in the formula. Its shape must be the same as that of x1.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x1</td>
      <td>Input</td>
      <td>Forward Softmax output, corresponding to x1 in the formula. Its shape must be the same as that of grad.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Backward scaling factor, corresponding to x2 in the formula. It can be a scalar or a tensor with the same shape as grad.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output gradient of backward computation, corresponding to y in the formula. Its shape and data type must be the same as those of grad.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axes</td>
      <td>Attribute</td>
      <td><ul><li>Reduction axis, corresponding to axes in the formula. The default is -1 for the Host OpDef entry and 1 for the graph entry.</li><li>Only the last dimension is supported. In graph mode, set it explicitly to the axis index of the last dimension (for example, -1).</li></ul></td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keep_dims</td>
      <td>Attribute</td>
      <td><ul><li>Whether to retain the reduced dimension, corresponding to keep_dims in the formula.</li><li>The default is true, and currently only true is supported.</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## Constraints

- The data types of `grad`, `x1`, `x2`, and `y` must be the same, and all support FLOAT, FLOAT16, and BFLOAT16.
- Only the ND data format is supported for all tensors. The shapes of `grad` and `x1` must be the same. `x2` supports a scalar or a tensor with the same shape as `grad`.
- `grad` and `x1` support 2 to 6 dimensions; in fusion pass scenarios, the inputs support 1 to 6 dimensions.
- Dynamic shape is not supported.
- `axes` only supports the last dimension, and `keep_dims` currently only supports true.

## Invocation Description

| Invocation method | Sample code | Description |
| :---- | :---- | :---- |
| Graph mode | [test_geir_softmax_grad_ext](examples/arch35/test_geir_softmax_grad_ext.cpp) | Calls the SoftmaxGradExt operator by constructing a graph through the [operator IR](op_graph/softmax_grad_ext_proto.h). |

## References

- [SoftmaxGradExtFusionPass](docs/SoftmaxGradExtFusionPass.md)
- [SoftmaxGradExtV2FusionPass](docs/SoftmaxGradExtV2FusionPass.md)
