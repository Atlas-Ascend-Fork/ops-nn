# LogsoftmaxV2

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

- Operator function: computes the LogSoftmax value of the input tensor.

- Formula:

  $$
  logsoftmax\left ( {{x}_{i}} \right )=log\left ( {\frac {{e}^{{x}_{i}}} {\sum ^{n-1}_{j=0} {{e}^{{x}_{j}}}}} \right )
  $$

  In the actual computation, the input maximum is subtracted and the log difference is computed directly to prevent floating-point overflow and underflow and ensure numerical stability.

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
      <td>logits</td>
      <td>Input</td>
      <td>The input parameter for the LogSoftmax computation, the x in the formula.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axes</td>
      <td>Optional attribute</td>
      <td>The axis on which LogSoftmax is performed. Only a single axis is supported. The default value is -1.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>logsoftmax</td>
      <td>Output</td>
      <td>The output tensor in the formula.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas inference products</term>, <term>Atlas training products</term>: The data types support FLOAT16 and FLOAT32.

## Constraints

None

## Invocation Description

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| aclnn invocation | [test\_aclnn\_log\_softmax\_v2](./examples/test_aclnn_log_softmax_v2.cpp) | Invokes the log_softmax_v2 operator through the [aclnnLogSoftmax](./docs/aclnnLogSoftmax_en.md) APIs |
| Graph-mode invocation | [test\_geir\_log\_softmax\_v2](./examples/test_geir_log_softmax_v2.cpp) | Invokes the log_softmax_v2 operator by building a graph through the [operator IR](./op_graph/log_softmax_v2_proto.h) |
