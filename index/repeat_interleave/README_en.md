# RepeatInterleave

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                          |    √  |
| <term>Ascend 950PR&950DT products</term>                          |    √  |
| <term>Atlas A3 products</term>    |    ×    |
| <term>Atlas A2 products</term>     |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    ×   |

## Function

- Operator function: Repeats the input tensor according to the corresponding number of times in repeats. If the repeat dimension is not specified, the input tensor is flattened first and then repeated element by element according to repeats; if the dimension is specified, each element is repeated along that dimension according to the corresponding number of times in repeats.

## Parameters

<table style="undefined;table-layout: fixed; width: 1250px"><colgroup>
  <col style="width: 60px">
  <col style="width: 60px">
  <col style="width: 310px">
  <col style="width: 150px">
  <col style="width: 60px">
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
      <td>Indicates the input tensor to be repeated.</td>
      <td>UINT8, UINT16, UINT32, UINT64, INT8, INT16, INT32, INT64, BOOL, FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>repeats</td>
      <td>Input</td>
      <td>Indicates the number of repetitions.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Indicates the output tensor after repetition is complete.</td>
      <td>UINT8, UINT16, UINT32, UINT64, INT8, INT16, INT32, INT64, BOOL, FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>Optional attribute</td>
      <td><ul><li>Indicates the dimension on which repetition is performed. The value range is [-n, n), where n is the number of dimensions of x.</li><li>If this attribute is not specified, the input tensor is flattened and then repeated.</li></ul></td>
      <td>int64_t</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- repeats must be a 0D/1D tensor. If it is a 1D tensor, the size of repeats must be 1 or the number of elements in x.
- Values in the repeats tensor must be natural numbers.
- The aclnn API uses the deterministic implementation by default.

## Invocation Description

| Invocation method | Invocation sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn invocation | [test_aclnn_repeat_interleave](./examples/test_aclnn_repeat_interleave.cpp) | Calls the RepeatInterleave operator through the [aclnnRepeatInterleave](./docs/aclnnRepeatInterleave.md) API (flatten and then repeat element by element according to repeats). |
| aclnn invocation | [test_aclnn_repeat_interleave_int](./examples/test_aclnn_repeat_interleave_int.cpp) | Calls the RepeatInterleave operator through the [aclnnRepeatInterleaveInt](./docs/aclnnRepeatInterleaveInt.md) API (flatten and then repeat according to the scalar repeats). |
| aclnn invocation | [test_aclnn_repeat_interleave_int_with_dim](./examples/test_aclnn_repeat_interleave_int_with_dim.cpp) | Calls the RepeatInterleave operator through the [aclnnRepeatInterleaveIntWithDim](./docs/aclnnRepeatInterleaveIntWithDim.md) API (repeat according to the scalar repeats along the dim dimension). |
| aclnn invocation | [test_aclnn_repeat_interleave_tensor](./examples/test_aclnn_repeat_interleave_tensor.cpp) | Calls the RepeatInterleave operator through the [aclnnRepeatInterleaveTensor](./docs/aclnnRepeatInterleaveTensor.md) API (for the i-th element of repeats, repeat i repeats[i] times). |
| aclnn invocation | [test_aclnn_repeat_interleave_with_dim](./examples/test_aclnn_repeat_interleave_with_dim.cpp) | Calls the RepeatInterleave operator through the [aclnnRepeatInterleaveWithDim](./docs/aclnnRepeatInterleaveWithDim.md) API (repeat element by element according to repeats along the dim dimension). |
| GE graph mode | [test_geir_repeat_interleave](./examples/test_geir_repeat_interleave.cpp) | Invokes the RepeatInterleave operator by building a graph through the [operator IR](./op_graph/repeat_interleave_proto.h). |
