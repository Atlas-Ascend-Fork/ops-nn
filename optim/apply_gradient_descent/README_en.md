# ApplyGradientDescent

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

- Operator function: Updates model parameters during gradient descent training.

- Formula:

  $$
  var = var - alpha \times delta
  $$

  Here, var denotes the model parameters to be updated, alpha denotes the learning rate, and delta denotes the gradient of the parameters.

- Precision: For FLOAT16 and BFLOAT16 inputs, the operator up-casts the inputs to FLOAT32 for the intermediate computation, then casts the result back to the input data type. Special values follow IEEE 754 semantics: NaN and Inf propagate bitwise from the inputs.

## Parameters

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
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
      <td>var</td>
      <td>Input</td>
      <td>The model parameters to be updated, var in the formula.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>Input</td>
      <td>The learning rate, which controls the step size of parameter updates, alpha in the formula.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>delta</td>
      <td>Input</td>
      <td>The gradient value of parameter var, delta in the formula.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>var</td>
      <td>Output</td>
      <td>The updated model parameters, var in the formula. The output shares the port name with the input var: the update is written in place into the input var's memory.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>use_locking</td>
      <td>Attribute</td>
      <td>A boolean attribute, defaults to False. In the current version it is a placeholder attribute kept for TensorFlow interface compatibility: the operator does not read it, and its value does not affect the result.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- The var and delta input tensors and the output var must have the same shape; alpha is a scalar input whose shape size must be 1.
- var, alpha, delta, and the output var must have the same data type, and only FLOAT, FLOAT16, and BFLOAT16 are supported.
- Input tensors must be contiguous in memory; non-contiguous tensors are not supported.
- When the inputs are empty tensors, the GEIR path returns an empty output directly without entering the operator computation.
- Inputs violating the constraints above are rejected with an error during graph compilation/tiling.

## Invocation Description

| Invocation method | Invocation sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| Graph-mode invocation | [test_geir_apply_gradient_descent](./examples/test_geir_apply_gradient_descent.cpp)   | Calls the ApplyGradientDescent operator by building a graph through the [operator IR](./op_graph/apply_gradient_descent_proto.h). |
