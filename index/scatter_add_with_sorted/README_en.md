# ScatterAddWithSorted

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                          |    √  |
| <term>Ascend 950PR&950DT products</term>                          |    √  |
| <term>Atlas A3 products</term>    |    √    |
| <term>Atlas A2 products</term>     |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    ×   |
|  <term>Kirin X90 processor series products</term> | √ |
|  <term>Kirin 9030 processor series products</term> | √ |

## Function

- Operator function: the deterministic implementation path of scatter_add (accumulation along dimension 0). It is called internally by aclnnScatterAdd on Ascend 950PR&950DT products after deterministic computation is enabled. Each row of value is accumulated into the corresponding row of var according to the row number given by sorted_index, and var serves as both input and output.
- The following requirements must be met during computation:
  - The data types of var and value must be the same.
  - The data types of sorted_index and pos must be INT32 or INT64.
  - pos is an optional input whose number of elements must be the same as that of sorted_index.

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
      <td>var</td>
      <td>Input</td>
      <td>The target tensor to be updated, an aclTensor on the Device side.</td>
      <td>FLOAT16, FLOAT32, INT32, BFLOAT16, INT8, UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value</td>
      <td>Input</td>
      <td>The values to be accumulated, an aclTensor on the Device side. Its shape corresponds to sorted_index and its data type is the same as that of var.</td>
      <td>FLOAT16, FLOAT32, INT32, BFLOAT16, INT8, UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>sorted_index</td>
      <td>Input</td>
      <td>The row indexes in ascending order (linear indexes), an aclTensor on the Device side.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>pos</td>
      <td>Input</td>
      <td>Optional input, the original position of each element in sorted_index before sorting, with the same number of elements as sorted_index, an aclTensor on the Device side.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>var</td>
      <td>Output</td>
      <td>The updated tensor, which is the same memory as the input var.</td>
      <td>FLOAT16, FLOAT32, INT32, BFLOAT16, INT8, UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>: INT8 and UINT8 are not supported for var or value.
- Kirin X90/Kirin 9030 processor series products: BFLOAT16 is not supported.

## Constraints

None

## Invocation Description

| Invocation method | Sample code | Description |
| --- | --- | --- |
| PyTorch API | [test_torch_scatter_add_with_sorted.py](examples/test_torch_scatter_add_with_sorted.py) | The operator is called through the `torch.Tensor.scatter_add_` API; the PyTorch framework internally routes this scenario to the ScatterAddWithSorted operator. |
