# LogsoftmaxGrad

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>     |     √    |
|  <term>Atlas training products</term>    |     √    |

## Function

- Operator function: completes the backpropagation of [LogSoftmax](../log_softmax_v2/README_en.md).

- Formula: the derivative of the LogSoftmax function can be computed with the following formula.
  The relationship between grad (the output gradient of the previous layer) and x (the forward output of LogSoftmax) is as follows, where sum indicates the sum along the axis specified by axis:

  $$
  y = grad - sum(grad) \cdot exp(x)
  $$

## Parameters

<table style="undefined;table-layout: fixed; width: 820px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 260px">
  <col style="width: 120px">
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
      <td>grad</td>
      <td>Input</td>
      <td>Gradient value of backpropagation, that is, the output gradient of the previous layer. It is grad in the formula.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td>Forward output value of LogSoftmax, x in the formula. The data type and shape are the same as those of grad.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>Optional attribute</td>
      <td>The axis on which the LogSoftmax backpropagation is performed. Only a single axis is supported. The default value is -1.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>The gradient value computed by backpropagation, y in the formula. The data type and shape are the same as those of grad.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas inference products</term>, <term>Atlas training products</term>: The data types support FLOAT16 and FLOAT32.

## Constraints

None

## Invocation Description

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| aclnn invocation | [test\_aclnn\_log\_softmax\_grad](./examples/test_aclnn_log_softmax_grad.cpp) | Invokes the log_softmax_grad operator through the [aclnnLogSoftmaxBackward](./docs/aclnnLogSoftmaxBackward_en.md) APIs |
