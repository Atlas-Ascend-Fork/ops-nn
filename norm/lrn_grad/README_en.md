# LRNGrad

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960PR products</term>   |     ×    |
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>   |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |

## Function

- Operator function: the LRNGrad operator computes the backward gradient of LRN (Local Response Normalization): inputs are organized in NCHW layout, the normalization window slides along the C dimension, D is recomputed from the input `x` (source of truth), and `y` participates only in the cross term.
- Formula:

$$
D_j = b + \alpha\sum_{k \in W(j)} x_k^2, \quad W(j) = [\max(0, j-r),\ \min(C-1, j+r)]
$$

$$
z_j = g_j \cdot D_j^{-\beta} - 2\alpha\beta \cdot x_j \sum_{k \in W(j)} \frac{y_k\, g_k}{D_k}
$$

where `r` is the attribute `depth_radius` (window radius, window width = 2r+1), `b`, α, and β are the attributes `bias`, `alpha`, and `beta`, and `g`, `x`, `y` are the inputs `grads`, `x`, and `y`.

- fp16 input: all on-chip intermediate computation uses fp32; the output is narrowed back to fp16.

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
      <th>Parameter</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>grads</td>
      <td>Input</td>
      <td>Upstream gradient dL/dy, g in the formula.</td>
      <td>FLOAT16, FLOAT32</td>
      <td>NCHW</td>
    </tr>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td>LRN forward input, source of truth for D, x in the formula.</td>
      <td>FLOAT16, FLOAT32</td>
      <td>NCHW</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Input</td>
      <td>LRN forward output, participates only in the cross term, y in the formula.</td>
      <td>FLOAT16, FLOAT32</td>
      <td>NCHW</td>
    </tr>
    <tr>
      <td>z</td>
      <td>Output</td>
      <td>Backward gradient dL/dx, z in the formula, same shape and dtype as grads.</td>
      <td>FLOAT16, FLOAT32</td>
      <td>NCHW</td>
    </tr>
    <tr>
      <td>depth_radius</td>
      <td>Optional attribute</td>
      <td>Normalization window radius, window width = 2*depth_radius+1, r in the formula.<ul><li>Default value: 5.</li></ul></td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>bias</td>
      <td>Optional attribute</td>
      <td>Denominator constant, b in the formula.<ul><li>Default value: 1.0.</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>Optional attribute</td>
      <td>Scale factor, TF semantics without dividing by the window width, α in the formula.<ul><li>Default value: 1.0.</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>Optional attribute</td>
      <td>Exponent, β in the formula.<ul><li>Default value: 0.5.</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- Inputs `grads/x/y` and output `z` must share the same shape and dtype, all 4-D.
- For fp16 input, intermediate computation uses fp32, narrowed back to fp16 at the exit.

  <table style="undefined;table-layout: fixed; width: 909px"><colgroup>
    <col style="width: 125px">
    <col style="width: 182px">
    <col style="width: 602px">
    </colgroup>
    <thead>
      <tr>
        <th>Item</th>
        <th>Specification</th>
        <th>Description</th>
      </tr>
    </thead>
    <tbody>
    <tr>
      <td>depth_radius</td>
      <td>0~48</td>
      <td>Window radius, window width = 2*depth_radius+1; host tiling selects the tiling key by the smallest RadiusCap bucket covering the radius.</td>
    </tr>
    <tr>
      <td>bias/alpha/beta</td>
      <td>bias and alpha: finite positive values; beta: a finite value</td>
      <td>D≥bias&gt;0 is the precondition for ln/exp numerical stability and the prevention of division by zero; NaN, ±Inf and non-positive values of bias or alpha, and NaN or ±Inf of beta, are rejected by host tiling validation. The cross-term coefficient 2*alpha*beta is computed in f64 on the host and narrowed to f32; when it exceeds the float range it becomes ±Inf and propagates with IEEE semantics.</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>FLOAT16/FLOAT32</td>
      <td>Inputs and output share the same dtype; fp16 intermediate computation uses fp32.</td>
    </tr>
    <tr>
      <td>shape</td>
      <td>4-D</td>
      <td>NCHW layout; the three inputs and the output share one shape; an empty tensor (any dim 0) yields an empty output; channel/spatial tails are handled by adaptive tiling.</td>
    </tr>
    </tbody>
    </table>

## Invocation

| Invocation Mode | Sample | Description |
| ---------------- | --------------------------- | --------------------------------------------------- |
| GE graph mode | [test_geir_lrn_grad](examples/test_geir_lrn_grad.cpp) | Invokes the LRNGrad operator via [operator IR](op_graph/lrn_grad_proto.h) graph construction (RunGraph), covering fp16/fp32 and multiple depth_radius buckets, 8 cases in total. |
