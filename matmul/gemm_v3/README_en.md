# GemmV3

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| ---- | :----:|
|Ascend 950PR&950DT products|√|
|Ascend 960DT products|√|
|Atlas A3 products|√|
|Atlas A2 products|√|
|Atlas 200I/500 A2 inference products|×|
|Atlas inference products|×|
|Atlas training products|×|

## Function

- Operator function: Computes α multiplied by the product of A and B, and then adds the product of β and the input C.
- Formula:

  $$
  y=α(A @ B) + βC
  $$
  Here, $A$, $B$, and $C$ are matrices with dimensions $(M, K)$, $(K, N)$, and $(M, N)$ respectively. $α$ and $β$ are scalar constants.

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
      <td>a</td>
      <td>Input</td>
      <td>Left matrix in the matrix multiplication operation.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>b</td>
      <td>Input</td>
      <td>Right matrix in the matrix multiplication operation.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>c</td>
      <td>Optional input</td>
      <td>Matrix participating in in-place accumulation; when c is omitted, only output y may be passed (preloaded C values in y are treated as input C).</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output matrix of the matrix multiplication and accumulation operation, accumulated in-place with c.</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>Attribute</td>
      <td>Scalar constant multiplied with the matrix multiplication result of a and b. The default value is 1.0.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>Attribute</td>
      <td>Scalar constant multiplied with the input c. The default value is 1.0.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>transpose_a</td>
      <td>Attribute</td>
      <td>Whether to transpose matrix a. The default value is false.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>transpose_b</td>
      <td>Attribute</td>
      <td>Whether to transpose matrix b. The default value is false.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>enable_hf32</td>
      <td>Attribute</td>
      <td>Whether to enable HF32 calculation. The default value is false.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- Empty tensors are not supported.
- c is optional (proto supports non-in-place addition, while the current implementation only supports in-place accumulation and non-in-place addition is not implemented).
- On Ascend 950PR&950DT products and Ascend 960DT products, only in-place accumulation is supported: when c is passed, output y must reuse input c; when c is omitted, only output y with preloaded C values may be passed; alpha and beta only support 1.0.
- Contiguous tensors are supported; [non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md) support only the transpose scenario.

## Invocation Description

<table style="undefined;table-layout: fixed; width: 900px"><colgroup>
    <col style="width: 170px">
    <col style="width: 300px">
    <col style="width: 430px">
    </colgroup>
    <thread>
      <tr>
        <th>Invocation method</th>
        <th>Sample code</th>
        <th>Description</th>
      </tr></thread>
    <tbody>
      <tr>
        <td>aclnn invocation</td>
        <td>test_aclnn_gemmv3</td>
        <td>Invokes the GemmV3 operator through the aclnnGemm interface with reference to the sample operator (Addmm routes to GemmV3 on Ascend 950PR&950DT products and Ascend 960DT products; see test_aclnn_gemmv3_accum for an in-place accumulation example)</td>
      </tr>
  </tbody></table>
