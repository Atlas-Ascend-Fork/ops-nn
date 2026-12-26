# ApplyAdagradD

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :--- | :---: |
| <term>Ascend 960DT products</term>       | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | √ |
| <term>Atlas training products</term> | √ |

> **EXPERIMENTAL** applies to ApplyAdagradD only on Ascend 950PR&950DT and Ascend 960DT products. On these products, use [InplaceApplyAdagrad](../inplace_apply_adagrad/README_en.md) instead.

## Function

- Operator function: ApplyAdagradD implements the core update operation of the adaptive gradient (Adagrad) algorithm, mainly used to update model parameters in optimizers.

Formula:

$$
\begin{aligned}
accum &+= grad \times grad \quad (\text{if update\_slots=true})\\
var &= var - lr \times grad \times (1 / \sqrt{accum})
\end{aligned}
$$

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
      <td>var</td>
      <td>Input</td>
      <td>The variable tensor.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>accum</td>
      <td>Input</td>
      <td>The variable tensor. It has the same type as "var".</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lr</td>
      <td>Input</td>
      <td>Learning-rate scalar. It has the same type as "var".</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad</td>
      <td>Input</td>
      <td>The gradient tensor. It has the same type and shape as "var".</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>var</td>
      <td>Output</td>
      <td>The updated var tensor. See Constraints for output semantics.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>accum</td>
      <td>Output</td>
      <td>The updated accum tensor. See Constraints for output semantics.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>update_slots</td>
      <td>Attribute</td>
      <td>Boolean, defaults to true. If true, the accum tensor is updated; otherwise the accum output equals the accum input.</td>
      <td>Bool</td>
      <td>-</td>
    </tr>
    <tr>
      <td>use_locking</td>
      <td>Attribute</td>
      <td>Boolean, defaults to false. If true, the update of the var and accum tensors is protected by a lock; otherwise the behavior is undefined but may exhibit less contention.</td>
      <td>Bool</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- **Shape constraints**: The input tensors var, accum, and grad must have exactly the same shape and data type; the input tensor lr must be a scalar, that is, a tensor with exactly one element (for example, shape [] or [1]).
- **Rank constraints**: The tensor rank range is [0, 8]; inputs with rank greater than 8 are rejected. Rank-0 scalar tensors and empty tensors containing zero-length dimensions are both accepted as inputs (the outputs of an empty tensor are also empty tensors).
- **Dynamic shape/rank**: The operator declares support for dynamic shapes (unknown dimensions denoted by -1) and dynamic rank (denoted by -2, where the shape is derived from the input var); shapes must be concretized before graph execution.
- **Format constraints**: All tensors are in ND format; inputs must be contiguous storage tensors, and non-contiguous inputs must be made contiguous by the caller first.
- **In-place update semantics**: During GE graph execution the outputs var/accum reuse the device memory of the corresponding inputs (in-place update), and the original input values are not preserved after the call; accum is updated if and only if update_slots=true — when update_slots=false the accum output equals the accum input — and var is always computed based on the updated accum.
- **Numeric behavior**: FLOAT16/BFLOAT16 inputs are accumulated and divided internally in FLOAT32 and then written back in the original type (rounded to nearest even); NaN/Inf inputs propagate per IEEE semantics; when accum=0 and grad≠0 the result is ±Inf, and when accum=0 and grad=0 the result is NaN.
- **Rejection scenarios**: When lr is not a scalar, tensor dtypes are inconsistent, or the var dtype is outside FLOAT16/BFLOAT16/FLOAT32, the operator rejects the call with an error at the Tiling/compilation stage.

## Invocation Description

| Invocation method | Sample code | Description |
| --- | --- | --- |
| GE graph mode | [test_geir_apply_adagrad_d.cpp](examples/test_geir_apply_adagrad_d.cpp) | Calls the ApplyAdagradD operator by building the graph through the [operator IR](op_graph/apply_adagrad_d_proto.h). |

Sample run command (requires an installed CANN development environment):

```bash
bash build.sh --run_example apply_adagrad_d graph --soc=ascend950
```

The sample uses fixed input shapes and all-one input data for functional demonstration (var/accum/grad shape {2, 3}, lr scalar, dtype bfloat16 by default and modifiable in the sample source code). It does not include precision validation and only verifies that the graph construction and graph execution path works; for precision validation please use the ST cases under `tests/st`.

## Applicable Scenarios

- ApplyAdagradD is suitable for sparse-gradient scenarios, especially in natural language processing and recommendation systems.
- The Adagrad optimizer maintains an independent learning rate for each parameter, which is suitable for sparse data.
- Because the accumulated squared gradient keeps growing, the learning rate decreases monotonically; therefore it is not suitable for long-term training scenarios.

## Precision and Performance

- **Precision**: The operator supports the FLOAT16, BFLOAT16, and FLOAT32 data types. For FLOAT16/BFLOAT16, internal computation uses FLOAT32 for accumulation and division to preserve precision, and the result is converted back to the original type at the end.
- **Performance**: The operator is implemented on the AscendC ElementwiseSch scheduling framework with automatic tiling and vectorized computation, fully utilizing NPU compute capability. Actual performance depends on tensor size, data type, and hardware platform.
