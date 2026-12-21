# index_put_with_sort_v2

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                       |    √     |
| <term>Ascend 950PR&950DT products</term>                       |    √     |
| <term>Atlas A3 products</term>    |    ×     |
| <term>Atlas A2 products</term> |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                              |    ×     |
| <term>Atlas training products</term>                              |    ×      |

## Function

- Operator function: performs the scatter operation, iterates over the corresponding values according to the values of pos_idx, and accumulates/replaces them at the positions of self pointed to by linear_index.

## Parameters

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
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
      <td>self</td>
      <td>Input/Output</td>
      <td>Destination tensor of the accumulate/replace operation</td>
      <td>INT64, INT32, FLOAT, FLOAT16, BFLOAT16, DT_BF16, INT8, UINT8, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>linear_index</td>
      <td>Input</td>
      <td>Index tensor, pointing to the corresponding positions of self</td>
      <td>INT64, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>pos_idx</td>
      <td>Input</td>
      <td>Index tensor, pointing to the corresponding positions of values</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>values</td>
      <td>Input</td>
      <td>Source tensor of the accumulate/replace operation</td>
      <td>INT64, INT32, FLOAT, FLOAT16, BFLOAT16, DT_BF16, INT8, UINT8, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indexed_sizes</td>
      <td>Attribute</td>
      <td>Required attribute that marks dimensions of self as indexed (1) or not indexed (0), starting from dimension 0 as a prefix; its length must be between 1 and the rank of self, and omitted trailing dimensions are treated as 0. For a 3D self, [1] is equivalent to [1,0,0]</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>accumulate</td>
      <td>Optional attribute</td>
      <td>true selects accumulation and false selects replacement; the default value is false</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- The rank of self must be between 1 and 8. The output shape is the same as that of self.
- Every dimension of self, linear_index, pos_idx, and values must be greater than 0. Empty tensors are not supported.
- linear_index and pos_idx must have identical shapes.
- Elements of linear_index are flattened offsets into self and must be in non-decreasing order. Entries with the same offset must be consecutive.
- pos_idx corresponds one-to-one with the sorted linear_index entries. Each pos_idx element gives the position of that sorted entry in the original values, thereby mapping it back to the original values entry.
- self and values must have the same data type.
- The length of indexed_sizes must be between 1 and the rank of self.
- When the op_api path enters the IndexPutWithSortV2 optimized path, values must satisfy the following shape constraints:
  - The rank of values must be at least rank(indices[0]). Each of the first rank(indices[0]) dimensions of values must equal the corresponding dimension of the original indices[0] or be 1.
  - The rank of values must be at least rank(indices[0]) plus the number of non-indexed trailing dimensions of self (rank(self)-indices.size()). Starting at dimension rank(indices[0]), each corresponding trailing dimension of values must equal that of self or be 1.
- A direct GE graph-mode call already receives linear_index, so the preceding op_api constraints on the original indices[0] do not apply to it. In this example, the first dimension of values equals the element count of linear_index, and its trailing dimensions exactly match the non-indexed trailing dimensions of self. No other GEIR broadcast combinations are claimed to be verified.

## Invocation Description

| Invocation method | Sample code                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn invocation | [IndexPutWithSortV2](../index_put_v2/op_api/aclnn_index_put_impl.cpp) | Invokes the index_put_with_sort_v2 operator through the [DeterministicProcess](../index_put_v2/docs/aclnnIndexPutImpl_en.md) interface. |
| GE graph mode | [950 GEIR example](examples/test_geir_index_put_with_sort_v2.cpp) | Invokes the operator in GE graph mode on Ascend 950PR&950DT products, covering default replacement and accumulation of consecutive duplicate indices with accumulate=true. The operator has no standalone op_graph prototype; see the [local REG_OP definition in the example](examples/test_geir_index_put_with_sort_v2.cpp) for its inputs and attributes. In the repository root, run `bash build.sh --run_example index_put_with_sort_v2 graph --soc=ascend950` to compile and run the sample. |
