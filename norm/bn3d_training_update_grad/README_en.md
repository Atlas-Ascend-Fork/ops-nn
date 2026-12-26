# BN3DTrainingUpdateGrad

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     √    |
|  <term>Atlas inference products</term>    |     √    |
|  <term>Atlas training products</term>    |     √    |

## Description

- Operator function: BN3DTrainingUpdateGrad is the per-channel parameter gradient reduction operator of the training backpropagation of 3D Batch Normalization (BN3D, which normalizes 5D tensors by channel). The operator reduces the gradient grads of the loss on the BN forward output y together with the forward input x, combined with the per-channel statistics batch_mean and batch_variance, along the batch and spatial dimensions (N, D, H, W), and obtains the gradient diff_scale of the loss on the scaling parameter gamma and the gradient diff_offset on the bias parameter beta. The channel axis is determined by the data format of grads (dim 1 for NCDHW/NCHW, and the last axis for NHWC). It is commonly used in the parameter gradient collection step of the BN3D training backward chain.

- float16/bfloat16 inputs are first upcast to float32 inside the kernel to participate in all intermediate operations and reductions, and the outputs diff_scale/diff_offset are always float32.

- Formula:

  $$
  x\_norm_{n,c,d,h,w} = \frac{x_{n,c,d,h,w} - batch\_mean_c}{\sqrt{batch\_variance_c + epsilon}}
  $$

  $$
  diff\_scale_c = \sum_{n,d,h,w} grads_{n,c,d,h,w} \cdot x\_norm_{n,c,d,h,w}
  $$

  $$
  diff\_offset_c = \sum_{n,d,h,w} grads_{n,c,d,h,w}
  $$

  Here:

  - c is the channel coordinate, and n and (d, h, w) are the batch and spatial coordinates respectively; per-channel statistics broadcast along the channel axis;
  - batch_variance uses the biased variance convention (E[x²]−E[x]²), and epsilon stays consistent with the forward BN3D;
  - diff_scale and diff_offset are always float32, with the same shape as batch_mean.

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
      <td>grads</td>
      <td>Input</td>
      <td>Gradient of the loss on the BN forward output y, that is, grads in the formula. The shape and data type must be exactly the same as those of x; when the rank is 2 or higher, the data format must also match x.</td>
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>NCDHW, NCHW, NHWC</td>
    </tr>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td>BN forward input, that is, x in the formula. The shape and data type must be exactly the same as those of grads; when the rank is 2 or higher, the data format must also match grads.</td>
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>NCDHW, NCHW, NHWC</td>
    </tr>
    <tr>
      <td>batch_mean</td>
      <td>Input</td>
      <td>Per-channel mean, that is, batch_mean in the formula. The shape has 0 to 8 dims, with at most one non-1 dim equal to the channel count C of grads (for example, (C,) or (1,C,1,1)).</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>batch_variance</td>
      <td>Input</td>
      <td>Per-channel biased variance, that is, batch_variance in the formula. The shape has 0 to 8 dims, with at most one non-1 dim equal to the channel count C of grads (for example, (C,) or (1,C,1,1)).</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>diff_scale</td>
      <td>Output</td>
      <td>Gradient of the loss on the scaling parameter gamma, that is, diff_scale in the formula. The shape is the same as that of batch_mean.</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>diff_offset</td>
      <td>Output</td>
      <td>Gradient of the loss on the bias parameter beta, that is, diff_offset in the formula. The shape is the same as that of batch_mean.</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>Attribute</td>
      <td>Optional attribute. A small constant added to the variance, with the default value 0.0001, and it must stay consistent with the forward BN3D.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## Constraints

- The data types and shapes of grads and x must be exactly the same; when the rank is 2 or higher, their data formats must also be identical.
- The data formats of grads/x support only the named formats NCDHW, NCHW, and NHWC (corresponding to ranks 5, 4, and 4; other format and rank combinations are rejected when the rank is 2 or higher). Rank-1 inputs bypass the grads/x format-binding checks (accepted labels are still limited to the registered format set NCDHW/NCHW/NHWC): under the NHWC label the single axis is the channel axis (C equals the axis length), and under other labels the single axis is treated as a reduction axis (C=1, and the statistics must be all-1 forms). 0-D scalar inputs are not supported.
- Shapes of batch_mean/batch_variance: 0 to 8 dims, with at most one non-1 dim, which must equal the channel count C of grads (all-1 forms are accepted only when C=1); ranks greater than 8 or non-conforming forms are rejected at graph compilation. diff_scale/diff_offset have the same shape as batch_mean.
- batch_mean/batch_variance are consumed in the ND layout; their format labels are not validated, and labels whose memory layout is identical to ND (for example, NCHW with shape (1,C,1,1)) are executed in the ND layout.
- Capacity limits: all four input tensors must have at most 8 dims; the total element count of grads must not overflow the int64 range (about 9.2×10^18). Inputs exceeding any of these limits are rejected at graph compilation.
- Input shape descriptors may carry the sentinels -1 (undetermined dim value) and -2 (undetermined rank): the output shape inference passes both sentinels through (the outputs follow the shape descriptor of batch_mean); actual execution requires every dim to be resolved to a concrete non-negative value, and unresolved sentinels cause graph compilation to be rejected.
- Empty-tensor inputs: when the batch dim or any spatial dim is 0, the reduction follows the empty-sum convention and both outputs are all zeros; when the channel count C is 0, the outputs are empty tensors.
- epsilon is not range-checked: any float32 value (including 0, negative values, ±Inf, and NaN) is accepted and evaluated under IEEE-754 semantics in the float32 domain; when batch_variance + epsilon is negative, the corresponding channels of diff_scale are NaN (diff_offset is unaffected).
- Under extreme-value inputs (true values or intermediate quantities beyond the float32 representable range), the outputs may be NaN or ±Inf (legitimate overflow products of the float32 intermediate arithmetic, not errors).
- Inputs violating the above constraints are rejected at graph compilation by the host-side checks: missing required inputs raise Invalid_Argument (E13025); parameter-validation failures raise Invalid_Argument_Tensor_Dtype (EZ0021), Invalid_Argument_Tensor_Shape_Dim (EZ0012/EZ0013), Invalid_Argument_Tensor_Shape (EZ0010), Invalid_Argument_Tensor_Shape_Size (EZ0015), or Invalid_Argument_Tensor_Format (EZ0035/EZ0018), and graph compilation fails with the corresponding error log. Inputs outside the registered format/dtype combinations (for example, grads/x labeled ND or other unregistered formats at any rank) are not supported and are rejected at the operator information library matching stage with Not_Supported_Operator (EZ3004).

## Invocation Description

| Invocation method | Example code | Description |
| :--- | :--- | :--- |
| GE graph mode | [test_geir_bn3d_training_update_grad.cpp](examples/arch35/test_geir_bn3d_training_update_grad.cpp) | Invoke the BN3DTrainingUpdateGrad operator by building a graph through the [operator IR](op_graph/bn3d_training_update_grad_proto.h). |

Building and running the example requires the CANN development environment and the custom operator package to be installed (see the environment preparation section in the repository root README):

1. Install the CANN Toolkit and `source` its `set_env` script;
2. Build and install the custom operator package in this repository with `bash build.sh --pkg --soc=ascend950 --ops=bn3d_training_update_grad` (`--install-path` specifies the installation path), and `source` `bin/set_env.bash` in the installed package;
3. Build and run the example: `bash build.sh --run_example bn3d_training_update_grad graph cust --soc=ascend950` (cust indicates the custom operator package);
4. Expected output: graph compilation and execution succeed, printing two FLOAT32 outputs (shape (3,)), where the first element of diff_scale is 0.000000 (x equals batch_mean) and the first element of diff_offset is 240.000000 (N·D·H·W=2×4×5×6).
