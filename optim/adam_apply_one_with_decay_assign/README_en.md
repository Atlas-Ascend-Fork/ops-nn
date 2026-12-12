# AdamApplyOneWithDecayAssign

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
|:---|:---:|
| <term>Ascend 960DT products</term>       | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | √ |

## Function

- Performs one fused Adam update with weight decay and updates the parameter in place. The operator has 11 inputs and 3 outputs and supports broadcasting.
- The output ports `input1`, `input2`, and `input3` have the same names as their corresponding inputs (GE inplace aliases). They contain the updated second moment, first moment, and parameters, respectively, and overwrite the original inputs.
- Formulas:

$out\_input1 = input0^2 \times mul3\_x + input1 \times mul2\_x$

$out\_input2 = input2 \times mul0\_x + input0 \times mul1\_x$

$out\_input3 = input3 - \left(\frac{out\_input2}{\sqrt(out\_input1) + add2\_y} + input3 \times mul4\_x\right) \times input4$

- Broadcasting: `input0`, `input1`, `input2`, and `input3` must be broadcastable to one common shape. Because `input1`, `input2`, and `input3` are in-place states, each state shape must equal the common shape; `input0` may be broadcast to it. All three outputs have the common shape.

## Parameters

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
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
    <tr><td>input0</td><td>Input</td><td>Gradient, input0 in the formulas.</td><td>BFLOAT16, FLOAT16, FLOAT</td><td>ND</td></tr>
    <tr><td>input1</td><td>Input</td><td>Second moment. Shares Device memory with the output of the same name and is overwritten.</td><td>BFLOAT16, FLOAT16, FLOAT</td><td>ND</td></tr>
    <tr><td>input2</td><td>Input</td><td>First moment. Shares Device memory with the output of the same name and is overwritten.</td><td>BFLOAT16, FLOAT16, FLOAT</td><td>ND</td></tr>
    <tr><td>input3</td><td>Input</td><td>Parameters to update. Shares Device memory with the output of the same name and is overwritten.</td><td>BFLOAT16, FLOAT16, FLOAT</td><td>ND</td></tr>
    <tr><td>input4</td><td>Input</td><td>Learning rate.</td><td>BFLOAT16, FLOAT16, FLOAT</td><td>ND</td></tr>
    <tr><td>mul0_x</td><td>Input</td><td>First-moment decay coefficient beta1.</td><td>BFLOAT16, FLOAT16, FLOAT</td><td>ND</td></tr>
    <tr><td>mul1_x</td><td>Input</td><td>First-moment gradient coefficient 1-beta1.</td><td>BFLOAT16, FLOAT16, FLOAT</td><td>ND</td></tr>
    <tr><td>mul2_x</td><td>Input</td><td>Second-moment decay coefficient beta2.</td><td>BFLOAT16, FLOAT16, FLOAT</td><td>ND</td></tr>
    <tr><td>mul3_x</td><td>Input</td><td>Second-moment gradient coefficient 1-beta2.</td><td>BFLOAT16, FLOAT16, FLOAT</td><td>ND</td></tr>
    <tr><td>mul4_x</td><td>Input</td><td>Weight decay coefficient, mul4_x in the formula.</td><td>BFLOAT16, FLOAT16, FLOAT</td><td>ND</td></tr>
    <tr><td>add2_y</td><td>Input</td><td>Numerical stability term epsilon, added to the square root of the second moment.</td><td>BFLOAT16, FLOAT16, FLOAT</td><td>ND</td></tr>
    <tr><td>input1</td><td>Output</td><td>Updated second moment (out_input1), aliased with input input1.</td><td>BFLOAT16, FLOAT16, FLOAT</td><td>ND</td></tr>
    <tr><td>input2</td><td>Output</td><td>Updated first moment (out_input2), aliased with input input2.</td><td>BFLOAT16, FLOAT16, FLOAT</td><td>ND</td></tr>
    <tr><td>input3</td><td>Output</td><td>Updated parameters (out_input3), aliased with input input3.</td><td>BFLOAT16, FLOAT16, FLOAT</td><td>ND</td></tr>
</tbody></table>

## Constraints

- All inputs and outputs must have the same data type: BFLOAT16, FLOAT16, or FLOAT. The data format is ND.
- `input4`, `mul0_x`, `mul1_x`, `mul2_x`, `mul3_x`, `mul4_x`, and `add2_y` must be rank-0 scalars or tensors containing exactly one element.
- Valid ranges are `input4 > 0`, `mul0_x > 0`, `mul2_x > 0`, `mul1_x` and `mul3_x` in `[0, 1]`, `mul4_x >= 0`, and `add2_y > 0`.
- `input0` through `input3` must be broadcastable to a common shape. Each in-place state (`input1`, `input2`, and `input3`) must have that common shape. Invalid or incompatible shapes are rejected during InferShape/Tiling and reported through GE error logs.
- Dynamic shapes and dynamic rank are supported. Use `-1` for an unknown dimension and `-2` for unknown rank. Shapes must be resolved before execution and satisfy the broadcasting and inplace constraints. Rank and dimension limits are also subject to the GE and Broadcast frameworks.
- Inputs and outputs must be contiguous ND tensors; convert non-contiguous views before invocation. Empty tensors with zero-length dimensions are not supported. Rank-0 scalars are supported when they satisfy the common-shape and inplace rules.
- FLOAT16/BFLOAT16 inputs are computed in FLOAT32 and converted back to the input type. Avoid inputs that make `out_input1` negative or the denominator zero. NaN/Inf and such invalid numeric domains propagate according to the device Sqrt, Div, and related arithmetic rules; they are outside the normal Adam update domain.
- In GE graph mode, read outputs only after `RunGraph` returns successfully. The Graph, Session, and input/output Tensors must remain alive for the entire invocation.

## Invocation Description

| Invocation method | Sample code | Description |
|:---|:---|:---|
| GE graph mode | [test_geir_adam_apply_one_with_decay_assign](./examples/test_geir_adam_apply_one_with_decay_assign.cpp) | Calls AdamApplyOneWithDecayAssign by building a graph with the [operator IR](./op_graph/adam_apply_one_with_decay_assign_proto.h). |
