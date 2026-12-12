# AdamApplyOneWithDecay

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>         |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>  |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>     |     √    |
|  <term>Atlas training products</term>    |     √    |

## Function

- Operator function: Performs the single-step computation and update of the Adam optimization algorithm for one parameter (such as a weight) in the model.

- Formula:

$output0 = input0^2 \times mul3\_x + input1 \times mul2\_x$

$output1 = input2 \times mul0\_x + input0 \times mul1\_x$

$output2 = input3 - ((\frac{output1}{\sqrt{output0} + add2\_y}) + input3 \times mul4\_x) \times input4$

## Parameters

<table style="undefined;table-layout: fixed; width: 910px"><colgroup>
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
    <td>input0</td>
    <td>Input</td>
    <td>Gradient data, input0 in the formula.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input1</td>
    <td>Input</td>
    <td>Second moment, input1 in the formula.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input2</td>
    <td>Input</td>
    <td>First moment, input2 in the formula.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input3</td>
    <td>Input</td>
    <td>Parameter to be updated, input3 in the formula.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>input4</td>
    <td>Input</td>
    <td>Learning rate, input4 in the formula. Values must be greater than 0.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul0_x</td>
    <td>Input</td>
    <td>Beta1 coefficient, mul0_x in the formula. Values must be greater than 0.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul1_x</td>
    <td>Input</td>
    <td>1 - beta1 coefficient, mul1_x in the formula. Values must range from 0 to 1.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul2_x</td>
    <td>Input</td>
    <td>Beta2 coefficient, mul2_x in the formula. Values must be greater than 0.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul3_x</td>
    <td>Input</td>
    <td>1 - beta2 coefficient, mul3_x in the formula. Values must range from 0 to 1.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>mul4_x</td>
    <td>Input</td>
    <td>Weight decay coefficient, mul4_x in the formula. Values must be greater than or equal to 0.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>add2_y</td>
    <td>Input</td>
    <td>Term for improving numerical stability, add2_y in the formula. Values must be greater than 0.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output0</td>
    <td>Output</td>
    <td>Updated second moment, output0 in the formula.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output1</td>
    <td>Output</td>
    <td>Updated first moment, output1 in the formula.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>output2</td>
    <td>Output</td>
    <td>Updated parameters, output2 in the formula.</td>
    <td>BFLOAT16, FLOAT16, FLOAT</td>
    <td>ND</td>
    </tr>
</tbody></table>

## Constraints

- All inputs and outputs must have the same data type (identical to input0).
- The shapes of the first four inputs (input0 through input3) must be broadcastable to the output shapes; the three outputs have the same shape, which is the broadcast result of the first four inputs; the remaining seven inputs (input4, mul0_x, mul1_x, mul2_x, mul3_x, mul4_x and add2_y) must be scalars (single-element tensors).
- input4 must be greater than 0; mul0_x and mul2_x must be greater than 0; mul1_x and mul3_x must range from 0 to 1; mul4_x must be greater than or equal to 0; add2_y must be greater than 0.
- The rank of inputs and outputs is limited to 8 (broadcast framework limitation).
- Dynamic shape (-1) and dynamic rank (-2) are supported.
- Empty tensor inputs are not supported (inputs with a zero-length dimension or zero elements are rejected in the tiling phase); rank-0 scalar tensors are supported as inputs (participating in broadcasting).
- Non-contiguous tensor inputs are not supported; inputs must be contiguous ND tensors.
- The operator performs non-in-place updates: the three outputs are independently allocated, there is no input write-back path, and input tensor data remains unchanged after the call.
- Precision behavior: FLOAT16 and BFLOAT16 inputs are computed through FP32 intermediate values and written back in the original data type.
- Special values: NaN/Inf inputs propagate according to floating-point arithmetic rules without special handling; when output0 is negative or the inputs contain NaN/Inf, sqrt/division produces NaN or Inf according to floating-point rules.
- Invalid inputs with non-broadcastable shapes or inconsistent data types will cause the call to fail, being rejected in the InferShape/tiling phase respectively.

## Invocation Description

| Invocation method | Invocation sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| GE graph mode | [test_geir_adam_apply_one_with_decay](./examples/test_geir_adam_apply_one_with_decay.cpp)   | Calls the AdamApplyOneWithDecay operator by building a graph with the [operator IR](./op_graph/adam_apply_one_with_decay_proto.h). |
