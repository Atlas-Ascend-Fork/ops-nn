# InplaceUpdate

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                     |     √    |
| <term>Ascend 950PR&950DT products</term>                     |     √    |
| <term>Atlas A3 products</term>   |    √     |
| <term>Atlas A2 products</term>    |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                               |    ×     |
| <term>Atlas training products</term>                               |    ×     |

## Description

- Operator function: according to the row positions specified by indices, updates the corresponding rows of v into a copy of x, and returns the update result through the output y. The input x itself is not modified.

- Formula:

$$
y = x.copy();\quad y[\text{indices}[i], ...] = v[i, ...]
$$

## Parameters

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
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
      <td>x</td>
      <td>Input</td>
      <td>Input tensor, i.e. the x in the formula. It is the data source of the row update, its content is not modified, and it supports rank>=1.</td>
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>Input</td>
      <td>One-dimensional vector of the int32 type, specifying the indices to be updated.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>v</td>
      <td>Input</td>
      <td>Update value tensor, with the same dtype as x; the size of the 0th dimension equals the length of indices.</td>
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor, i.e. the y in the formula. It is the new tensor produced by updating the rows of a copy of x specified by indices with v. Its shape is the same as x and its dtype is the same as x.</td>
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- The data types of x and v must be the same (FLOAT16 or FLOAT), and the data type of indices must be INT32.
- The ranks of x and v must satisfy rank>=1; indices must be a one-dimensional tensor; v.shape[0] must equal the length of indices, and x.shape[1:] must equal v.shape[1:].
- The value range of indices elements is [0, x.shape[0]). Out-of-range elements (negative values or values greater than or equal to x.shape[0]) are silently skipped without raising an error.
- When indices contain duplicate values, the update result of the duplicated rows is non-deterministic.

## Invocation Description

<table><thead>
  <tr>
    <th>Invocation method</th>
    <th>Invocation sample</th>
    <th>Description</th>
  </tr></thead>
<tbody>
  <tr>
    <td>Graph-mode invocation</td>
    <td><a href="./examples/test_geir_inplace_update.cpp">test_geir_inplace_update</a></td>
    <td>Invoke the InplaceUpdate operator by building a graph through the <a href="./op_graph/inplace_update_proto.h">operator IR</a>.</td>
  </tr>
</tbody>
</table>
