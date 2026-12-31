# Operator List

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-17T11:58:35.602Z pushedAt=2026-11-18T02:41:59.449Z nl=2 -->

> Note:
>
> - **Operator directory**: The directory name is the lowercase underscore form of the operator name. Each directory contains all deliverables of the operator, including code implementation, examples, and documentation. For details about the directory, see the [project directory](./install/dir_structure.md).
>
> - **Operator execution hardware unit**: Most operators run on AI Core, and a few run on AI CPU. By default, operators mentioned in the project generally refer to AI Core operators. For details about AI Core and AI CPU, see "Concept Principles and Terms > Hardware Architecture and Data Processing Principles" in [*Ascend C Operator Development*](https://hiascend.com/en/document/redirect/CannCommunityOpdevAscendC).
> - **Operator API list**: To facilitate operator calls, CANN provides a set of C APIs to execute operators, generally prefixed with aclnn. For the full list of APIs, see the [aclnn list](op_api_list.md).
> - **V version evolution**: Some operators have multiple V versions. Use the highest V version (higher versions are compatible with all capabilities of lower versions).

All operator categories and operators provided by the project are as follows:

<table><thead>
  <tr>
    <th rowspan="2">Category</th>
    <th rowspan="2">Directory</th>
    <th colspan="2">Implementation</th>
    <th>aclnn Call</th>
    <th>Graph Mode Call</th>
    <th rowspan="2">Operator Execution Hardware Unit</th>
    <th rowspan="2">Description</th>
  </tr>
  <tr>
    <th>op_kernel</th>
    <th>op_host</th>
    <th>op_api</th>
    <th>op_graph</th>
  </tr></thead>
<tbody>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/celu/README_en.md">celu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>An Ascend hardware-optimized implementation of the standard CeLU activation function, used for network nonlinear modeling to ensure training stability and improve runtime efficiency.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/celu_v2/README_en.md">celu_v2</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Outputs positive values directly and negative values through a smooth exponential curve.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/cla_gate_quant/README_en.md">cla_gate_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses CLA two-way head-wise gate weighting with MX dynamic block quantization, supporting FP8/FP4 single-axis or dual-axis quantized output.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/cla_gate_backward/README_en.md">cla_gate_backward</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>The backward operator corresponding to ClaGateQuant, without gradient quantization.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/clipped_swiglu/README_en.md">clipped_swiglu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>A truncated Swish gated linear unit activation function that computes SwiGlu of x. Compared with the SwiGlu operator, this operator adds input parameters groupIndex, alpha, limit, bias, and interleaved to support the SwiGlu variant used by the GPT-OSS model and the grouping use case used by the MoE model.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/clipped_swiglu_grad/README_en.md">clipped_swiglu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward operator of the truncated Swish gated linear unit activation function. Computes the gradient of input x, gradXOut.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/confusion_softmax_grad/README_en.md">confusion_softmax_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fused operator that fuses the mul, sum, and sub operators.</td>
  </tr>
    <tr>
    <td>activation</td>
    <td><a href="../../activation/elu/README_en.md">elu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Calls the exponential linear unit activation function ELU for each element x in the input tensor self, and stores the result in the output tensor out.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/elu_grad/README_en.md">elu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation gradient of the Elu operation.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/elu_grad_v2/README_en.md">elu_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward computation of the activation function. Outputs the gradient of the forward input of the ELU activation function.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/erfinv/README_en.md">erfinv</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Inverse function of the Gaussian error function erf.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/fast_gelu/README_en.md">fast_gelu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fast Gaussian error linear unit activation function.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/fast_gelu_grad/README_en.md">fast_gelu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>FastGelu backward propagation.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/fast_gelu_v2/README_en.md">fast_gelu_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs nonlinear activation on the input features. Uses clipping and polynomial approximation to replace the complex computation of the original GELU.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/fatrelu_mul/README_en.md">fatrelu_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Splits the input tensor into two tensors along the last dimension: x1 and x2. Performs Threshold computation on the left tensor x1, and multiplies the result by x2.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/fused_bias_leaky_relu/README_en.md">fused_bias_leaky_relu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>A three-in-one forward operator combining BiasAdd, LeakyReLU, and Scale. Corresponds to the MMCV FusedBiasLeakyReLU forward.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/fused_bias_leaky_relu_grad/README_en.md">fused_bias_leaky_relu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>A three-in-one backward gradient operator combining BiasAdd, LeakyReLU, and Scale. Corresponds to the MMCV FusedBiasLeakyReLU backward.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/ge_glu_grad_v2/README_en.md">ge_glu_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the backward of aclnnGeGlu and aclnnGeGluV3.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/ge_glu_v2/README_en.md">ge_glu_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Gaussian error linear unit activation gating function. Extends aclnnGeGlu with the function of setting the data block direction for the activation function operation.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/gelu/README_en.md">gelu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Gaussian error linear unit activation function.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/gelu_grad/README_en.md">gelu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation operator of the activation function, used to compute the gradient of the Gelu activation function.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/gelu_grad_v2/README_en.md">gelu_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/gelu_mul/README_en.md">gelu_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Splits the input tensor into two tensors, x1 and x2, along the last dimension. Performs GELU computation on the left tensor x1, and multiplies the result by x2.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/gelu_quant/README_en.md">gelu_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses GeluV2 with DynamicQuant/AscendQuantV2. Performs GELU activation on the input data self, then performs quantization on the activation result and outputs the quantized result.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/gelu_v2/README_en.md">gelu_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/glu/README_en.md">glu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>GLU is a gated linear unit function. It splits the input tensor into two tensors along the specified dimension dim, and multiplies the first part tensor by the Sigmoid function output of the second part tensor element-wise.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/glu_grad/README_en.md">glu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the backward of Glu.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hard_shrink/README_en.md">hard_shrink</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Sets elements whose absolute value is less than or equal to the threshold lambd in the input tensor to zero, and keeps elements greater than the threshold unchanged.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hard_shrink_grad/README_en.md">hard_shrink_grad</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hard_sigmoid/README_en.md">hard_sigmoid</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Activation function that performs the HardSigmoid transform element-wise on the input tensor self and outputs a tensor with the same shape as the input.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hard_sigmoid_grad/README_en.md">hard_sigmoid_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Corresponds to the backward propagation gradient of the Hardsigmoid operation.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hard_swish/README_en.md">hard_swish</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hard_swish_grad/README_en.md">hard_swish_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Gradient function of the piecewise linear activation function HardSwish. See the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hard_swish_grad_v2/README_en.md">hard_swish_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of aclnnHardswish, which completes the gradient computation of the tensor self.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/hardtanh_grad/README_en.md">hardtanh_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward of the activation function aclnnHardtanh.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/heaviside/README_en.md">heaviside</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the Heaviside step function for each element of the input tensor, used as the activation function of the model.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/leaky_relu/README_en.md">leaky_relu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/leaky_relu_grad/README_en.md">leaky_relu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/log_sigmoid/README_en.md">logsigmoid</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/logsigmoid_grad/README_en.md">logsigmoid_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation gradient of the corresponding logsigmoid operation.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/log_softmax_grad/README_en.md">log_softmax_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For contribution guidelines, see <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/log_softmax_v2/README_en.md">log_softmax_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For contribution guidelines, see <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/mish/README_en.md">mish</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>A self-regularizing non-monotonic neural network activation function.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/mish_grad/README_en.md">mish_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For contribution guidelines, see <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/p_relu/README_en.md">p_relu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>An activation function that returns the value when it is greater than 0, and returns the product of the weight and the value when it is less than 0.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/p_relu_grad_reduce/README_en.md">p_relu_grad_reduce</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>The vector computation part of the backward propagation gradient implementation corresponding to PRelu.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/p_relu_grad_update/README_en.md">p_relu_grad_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The reduce computation part of the backward propagation gradient implementation corresponding to PRelu.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/relu/README_en.md">relu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/relu_grad/README_en.md">relu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation gradient of the ReLU operation.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/relu_grad_v2/README_en.md">relu_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation gradient of the ReLUV2 operation.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/relu_v2/README_en.md">relu_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Activation function. Returns a tensor with the same shape as the input tensor. For each value, if it is greater than or equal to 0, the value is kept; otherwise, 0 is returned.</td>
  </tr>
    <tr>
    <td>activation</td>
    <td><a href="../../activation/relu6/README_en.md">relu6</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>ReLU6 is a bounded ReLU activation function that clamps the output to the [0, 6] range. It provides numerical stability, overflow resistance, and suitability for quantization and edge inference. It is widely used in lightweight convolutional neural networks.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/relu6_grad/README_en.md">relu6_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation gradient of the ReLU6 operation. For positions where the forward input falls in the open interval (0, 6), the upstream gradient is passed through. For positions outside the interval (including the endpoints 0 and 6), 0 is output.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/relu6_d/README_en.md">relu6_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>ReLU6 activation function with a scaling factor. Computes y = min(max(x, 0), 6*scale) element-wise for the input, clamping the output to the [0, 6*scale] range. When scale defaults to 1.0, it is equivalent to standard ReLU6. It is suitable for activation layers in lightweight networks and low-precision quantization use cases.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/selu/README_en.md">selu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the SELU (Scaled Exponential Linear Unit) activation function element-wise for the input tensor.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/selu_grad/README_en.md">selu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the backward gradient computation of the SELU activation function. Given the upstream gradient gradients and the forward output outputs, computes the output gradient element-wise.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/shrink/README_en.md">shrink</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a nonlinear transformation on the input tensor. Based on the relationship between the input value self and the threshold lambd, scales and offsets the input through the offset bias.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/sigmoid/README_en.md">sigmoid</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/sigmoid_grad/README_en.md">sigmoid_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/silu_grad/README_en.md">silu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/situ_glu/README_en.md">situ_glu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>SiTU gated linear unit activation function. Splits the input tensor into gated and upper-path halves along the specified dimension, and computes the output according to the SiTU formula.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/situ_glu_grad/README_en.md">situ_glu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient computation of the SiTU gated linear unit activation function. Computes the input gradient according to the upstream gradient and forward input.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softmax_cross_entropy_with_logits/README_en.md">softmax_cross_entropy_with_logits</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the cross entropy loss of softmax and cross entropy, and returns the backward gradient for the input logits.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softmax_grad_ext/README_en.md">softmax_grad_ext</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fused extension operator for Softmax backward propagation that computes the input gradient from the upstream gradient, the forward Softmax output, and the scaling factor.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softmax_grad/README_en.md">softmax_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the backward propagation of softmax.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softmax_v2/README_en.md">softmax_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Computes the Softmax value for the input tensor.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softplus/README_en.md">softplus</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Activation function that maps any real number to the positive range.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softplus_grad/README_en.md">softplus_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation operator of the Softplus activation function. Formula: backprops = gradients × sigmoid(features).</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softplus_v2/README_en.md">softplus_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Softplus activation function. Outputs (1/beta)×log(1+exp(beta×x)) when the product of beta and x does not exceed threshold; otherwise outputs x directly.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softplus_v2_grad/README_en.md">softplus_v2_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the backward propagation of softplus.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softshrink/README_en.md">softshrink</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the Softshrink activation function to the input tensor.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/soft_shrink_grad/README_en.md">soft_shrink_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the backward gradient computation of the SoftShrink activation function. Given the upstream gradient and the forward input, determines element-wise whether the absolute value exceeds the threshold lambd. If it does, the gradient is passed through; otherwise, it is set to zero.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softsign/README_en.md">softsign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies the Softsign activation function to the input tensor: y = x / (1 + |x|), with the output range (-1, 1).</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/softsign_grad/README_en.md">softsign_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the backward gradient computation of the Softsign activation function. Given the upstream gradient gradients and the forward input features, computes the output gradient element-wise.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/squared_relu/README_en.md">squared_relu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The SquaredRelu function is a variant of the standard Relu function. Its main feature is squaring the output of the Relu function. It is often used as the activation function of a model.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swi_glu/README_en.md">swi_glu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Swish gated linear unit activation function. Implements the SwiGlu computation of x.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swi_glu_grad/README_en.md">swi_glu_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the backward computation of aclnnSwiGlu and computes the backward gradient of x for SwiGlu.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swiglu_group/README_en.md">swiglu_group</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Executes the SwiGLU activation and implements the SwigluGroup computation of input x, outputting an activation result of the same data type as x.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swiglu_group_grad/README_en.md">swiglu_group_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the backward gradient computation of the ClampedSwiglu activation function. Recomputes the clamp mask and sigmoid from the upstream gradient grad_y and the forward input x, and outputs grad_x and optional grad_weight. Supports dynamic grouping by group_index and weight gradient computation for MoE use cases.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swiglu_group_quant/README_en.md">swiglu_group_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs grouped low-bit quantization after the SwiGlu activation function and implements the SwigluGroupQuant computation of input x. Supports FP8 quantized output.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swiglu_group_quant_with_dual_axis/README_en.md">swiglu_group_quant_with_dual_axis</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses ClippedSwiGLU with MX quantization in two directions, and outputs FP8 results for the last axis and the second-to-last axis along with E8M0 scaling factors.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swiglu_group_quant_grad/README_en.md">swiglu_group_quant_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the backward gradient computation of the grouped quantization of the SwiGLU activation function. Used to compute the gradient of input x and the gradient of input weight.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swiglu_backward_group_quant_with_dual_axis/README_en.md">swiglu_backward_group_quant_with_dual_axis</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fused SwiGLU backward computation with Clamp and weight, with dual-axis MX quantization. Supports FP16/BF16 input, FP16/BF16/FP32 weight, and FP8 E4M3FN/E5M2 output. Supported only on Ascend 950.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swish/README_en.md">swish</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/swish_grad/README_en.md">swish_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of the Swish activation function, used to compute the gradient of the Swish activation function.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/threshold/README_en.md">threshold</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a threshold operation on the input x. Returns 1 when the elements in x are greater than threshold; otherwise, returns 0.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/threshold_v2/README_en.md">threshold_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a threshold operation on the input x. Returns the elements when the elements in x are greater than threshold; otherwise, returns value.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/threshold_grad_v2/README_en.md">threshold_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the backward computation of the threshold forward operation: out = (features > threshold) ? gradients : 0. threshold is an input tensor and is broadcast with other inputs.</td>
  </tr>
  <tr>
    <td>activation</td>
    <td><a href="../../activation/threshold_grad_v2_d/README_en.md">threshold_grad_v2_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Completes the backward computation of the threshold forward operation: out = (self > threshold) ? gradOutput : 0. Equivalent to ReluGrad when threshold == 0.</td>
  </tr>
  <tr>
    <td>control</td>
    <td><a href="../../control/assert/README_en.md">assert</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Asserts that the given condition is true. If the input tensor input_condition is determined to be false, prints the tensor list in input_data.</td>
  </tr>
  <tr>
    <td>control</td>
    <td><a href="../../control/assert_async/README_en.md">assert_async</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Asserts that a single-element condition tensor is non-zero. Prints a message and triggers operator failure when it is zero. Semantics align with torch._assert_async in PyTorch.</td>
  </tr>
  <tr>
    <td>control</td>
    <td><a href="../../control/npu_get_float_status/README_en.md">npu_get_float_status</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Reads the NPU hardware floating-point overflow status register and outputs a fixed all-zero tensor.</td>
  </tr>
  <tr>
    <td>control</td>
    <td><a href="../../control/sleep/README_en.md">sleep</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Puts the NPU device to sleep for a specified number of clock cycles. Implements precise delay control through busy waiting. Semantics align with torch.cuda._sleep in CUDA.</td>
  </tr>
  <tr>
    <td>control</td>
    <td><a href="../../control/npu_alloc_float_status/README_en.md">npu_alloc_float_status</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Allocates eight float32 zero-value tensors for NPU overflow status detection.</td>
  </tr>
  <tr>
    <td>control</td>
    <td><a href="../../control/npu_clear_float_status/README_en.md">npu_clear_float_status</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Clears the NPU floating-point overflow status register and outputs a fixed eight float32 zero values.</td>
  </tr>
  <tr>
    <td>control</td>
    <td><a href="../../control/update_tensor_desc/README_en.md">update_tensor_desc</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Updates the output tensor description (tensor_desc). Writes the target dimension count and each dimension size into fixed slots of a 128 x int64 description buffer, leaving the remaining slots unchanged. Used for TensorDesc updates in dynamic shape scenarios.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/active_rotated_filter/README_en.md">active_rotated_filter</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>×</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Reorders filter elements using an index table to produce a filter for each rotation.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/active_rotated_filter_grad/README_en.md">active_rotated_filter_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>×</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Accumulates gradients from all rotations at the original filter positions.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/conv3d_backprop_filter_v2/README_en.md">conv3d_backprop_filter_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the gradient ∂L/∂w of the 3D convolution kernel weight tensor w.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/conv3d_backprop_input_v2/README_en.md">conv3d_backprop_input_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the gradient of the input tensor x with respect to the loss function L, ∂L/∂x, in 3D convolution forward propagation.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/conv3d_transpose_v2/README_en.md">conv3d_transpose_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the gradient of the transpose (deconvolution) of 3D convolution with respect to the input.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/conv3d_v2/README_en.md">conv3d_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements 3D convolution.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/conv2d_v2/README_en.md">conv2d_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements 2D convolution.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/conv3d/README_en.md">conv3d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements 3D convolution rt1.0.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/conv2d/README_en.md">conv2d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements 2D convolution rt1.0.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/convolution_backward/README_en.md">convolution_backward</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of convolution. Computes the gradients of the input, weight, and bias according to the output mask settings. This function supports 1D, 2D, and 3D convolution.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/convolution_forward/README_en.md">convolution_forward</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements the convolution function. Supports 1D convolution, 2D convolution, and 3D convolution, as well as transposed convolution, dilated convolution, and grouped convolution.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/deformable_conv2d/README_en.md">deformable_conv2d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements the convolution function. Supports 2D convolution, as well as deformable convolution and grouped convolution.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/deformable_offsets/README_en.md">deformable_offsets</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>A function used to compute the output of deformable convolution. By introducing the offsets parameter, the position of the convolution kernel on the input feature map can be dynamically adjusted to adapt to irregular geometric variations.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/deformable_offsets_grad/README_en.md">deformable_offsets_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The DeformableOffsets operator collects the feature sampling points used for convolution according to offsets (the offset values of kernel sampling points) and reorganizes them to facilitate convolution computation by the Conv2d operator. DeformableOffsetsGrad is the backward of this process.</td>
  </tr>
  <tr>
    <td>conv</td>
    <td><a href="../../conv/depthwise_conv2d/README_en.md">depthwise_conv2d</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements 2D depthwise convolution. Each input channel is convolved independently, equivalent to Conv2D with groups equal to the number of channels. It is replaced by Conv2D through a fusion pass for execution.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_abs/README_en.md">foreach_abs</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise absolute value operation on each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_acos/README_en.md">foreach_acos</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise arccosine operation on each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_a_cos_inplace/README_en.md">foreach_a_cos_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the arccosine of each tensor in the input tensor list element-wise and updates the result in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_add_list/README_en.md">foreach_add_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Adds the elements of two tensor lists one by one, with the coefficient adjustable through the alpha parameter.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_add_list_inplace/README_en.md">foreach_add_list_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes x1+alpha*x2 element-wise for two tensor lists and writes the result back to the first list in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_add_scalar/README_en.md">foreach_add_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Adds the specified tensor value to each tensor in the tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_add_scalar_list/README_en.md">foreach_add_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise addition on the input tensor list and the input scalar list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_addcdiv_list/README_en.md">foreach_addcdiv_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise addition, multiplication, and division on multiple tensors. Divides x2_i by x3_i element-wise, multiplies the result by scalars, and adds it to x1_i.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_addcdiv_scalar/README_en.md">foreach_addcdiv_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise addition, multiplication, and division on multiple tensors. Divides x2_i by x3_i element-wise, multiplies the result by scalar, and adds it to x1_i.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_addcdiv_scalar_list/README_en.md">foreach_addcdiv_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise addition, multiplication, and division on multiple tensors. Divides x2_i by x3_i element-wise, multiplies the result by scalars_i, and adds it to x1_i.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_addcmul_list/README_en.md">foreach_addcmul_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise multiplication on tensor list x2 and tensor list x3, multiplies the result by tensor scalars, and finally performs element-wise addition with tensor list x1.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_addcmul_scalar/README_en.md">foreach_addcmul_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise multiplication on tensor list x2 and tensor list x3, multiplies the result by tensor scalar, and finally performs element-wise addition with tensor list x1.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_addcmul_scalar_list/README_en.md">foreach_addcmul_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise multiplication on tensor list x2 and tensor list x3, then performs element-wise multiplication with tensor scalars, and finally performs element-wise addition with tensor list x1.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_asin/README_en.md">foreach_asin</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the arcsine function element-wise.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_atan/README_en.md">foreach_atan</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the arctangent function element-wise.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_binary_op/README_en.md">foreach_binary_op</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a binary operation on two tensor lists tensor-by-tensor and element-by-element. The operation type is selected by the op_code attribute, unifying multiple binary foreach operations into a single operator for easier graph fusion.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_copy/README_en.md">foreach_copy</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Copies the contents of two tensor lists.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_cos/README_en.md">foreach_cos</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the cosine function element-wise.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_cosh/README_en.md">foreach_cosh</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the hyperbolic cosine function element-wise.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_div_list/README_en.md">foreach_div_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise division for tensor list x1 and tensor list x2.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_div_list_inplace/README_en.md">foreach_div_list_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise division for two tensor lists and writes the result back to the first list in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_div_scalar/README_en.md">foreach_div_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes tensor list x divided by tensor scalar.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_div_scalar_list/README_en.md">foreach_div_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise division for tensor list x and scalar list scalars.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_erf/README_en.md">foreach_erf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the error function operation element-wise (also known as the Gaussian error function).</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_erfc/README_en.md">foreach_erfc</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the complementary error function operation element-wise, integrating from x to infinity.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_exp/README_en.md">foreach_exp</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the exponential operation on each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_expm1/README_en.md">foreach_expm1</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the exponential operation on each tensor in the input tensor list, then subtracts 1 from the result.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_lerp_list/README_en.md">foreach_lerp_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs interpolation on elements at corresponding positions in two tensor lists, where the tensor list weight is the interpolation coefficient.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_lerp_scalar/README_en.md">foreach_lerp_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs interpolation on elements at corresponding positions in two tensor lists, where the scalar weight is the interpolation coefficient.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_log/README_en.md">foreach_log</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the element-wise natural logarithm operation (ln(x)) on the tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_log_inplace/README_en.md">foreach_log_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the natural logarithm for each tensor in the input tensor list element-wise, and updates the result in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_log10/README_en.md">foreach_log10</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the base-10 logarithm function operation on each element in the tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_log1p/README_en.md">foreach_log1p</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the natural logarithm function operation on each element in the tensor list after adding one.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_log2/README_en.md">foreach_log2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the base-2 logarithm function operation on each element in the tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_maximum_list/README_en.md">foreach_maximum_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise comparison on tensor list x1 and tensor list x2, and computes the maximum value corresponding to each element.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_maximum_scalar/README_en.md">foreach_maximum_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise comparison on the tensor list and tensor scalar, and computes the maximum value corresponding to each element.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_maximum_scalar_list/README_en.md">foreach_maximum_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise comparison on tensor list x and scalar list scalars, and computes the maximum value corresponding to each element.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_minimum_list/README_en.md">foreach_minimum_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise comparison on tensor list x1 and tensor list x2, and computes the minimum corresponding to each element.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_minimum_scalar/README_en.md">foreach_minimum_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise comparison on tensor list x and tensor scalar, and computes the minimum corresponding to each element.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_minimum_scalar_list/README_en.md">foreach_minimum_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise comparison on tensor list x and scalar list scalars, and computes the minimum corresponding to each element.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_mul_list/README_en.md">foreach_mul_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise multiplication on two input tensor lists.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_mul_list_inplace/README_en.md">foreach_mul_list_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise multiplication on two tensor lists, and writes the result back to the first list in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_mul_scalar/README_en.md">foreach_mul_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs multiplication on each tensor in the input tensor list and tensor scalar.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_mul_scalar_inplace/README_en.md">foreach_mul_scalar_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Multiplies each tensor in the input tensor list by the same scalar element-wise, and updates the result in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_mul_scalar_list/README_en.md">foreach_mul_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise multiplication on the input tensor list and the scalar list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_neg/README_en.md">foreach_neg</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the opposite number of each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_non_finite_check_and_unscale/README_en.md">foreach_non_finite_check_and_unscale</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Traverses all tensors in scaledGrads to check whether Inf or NaN exists. If so, sets foundInf to 1.0; otherwise, keeps the value of foundInf unchanged. Then unscales all tensors in scaledGrads.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_norm/README_en.md">foreach_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a norm operation on each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_pow_list/README_en.md">foreach_pow_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a power operation on each tensor in the input tensor list (base x1, exponent x2).</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_pow_scalar/README_en.md">foreach_pow_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs an n-th power operation on each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_pow_scalar_and_tensor/README_en.md">foreach_pow_scalar_and_tensor</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs an exponentiation operation on each tensor in the input tensor list x, with the input scalar as the base.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_pow_scalar_list/README_en.md">foreach_pow_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs an exponentiation operation on each tensor in the input tensor list x, with the corresponding scalar in the scalar list exponent as the exponent.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_reciprocal/README_en.md">foreach_reciprocal</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the reciprocal operation on each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_round_off_number/README_en.md">foreach_round_off_number</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the rounding operation with the specified precision on each tensor in the input tensor list. The rounding method can be specified through roundMode.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sigmoid/README_en.md">foreach_sigmoid</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the Sigmoid function operation on each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sign/README_en.md">foreach_sign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the sign value of each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sin/README_en.md">foreach_sin</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the sine function operation on each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sinh/README_en.md">foreach_sinh</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the hyperbolic sine function operation on each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sqrt/README_en.md">foreach_sqrt</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the square root operation on each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sub_list/README_en.md">foreach_sub_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise subtraction on the two input tensor lists, and adjusts the subtraction coefficient through the alpha parameter.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sub_list_inplace/README_en.md">foreach_sub_list_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes x1-alpha*x2 element-wise for two tensor lists, and writes the result back to the first list in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sub_scalar/README_en.md">foreach_sub_scalar</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs subtraction on each tensor in the input tensor list and the tensor scalar.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sub_scalar_inplace/README_en.md">foreach_sub_scalar_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Subtracts the same scalar element-wise from each tensor in the input tensor list, and updates the result in place.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_sub_scalar_list/README_en.md">foreach_sub_scalar_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs element-wise subtraction on each tensor in the input tensor list and each scalar in the scalar list scalars.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_tan/README_en.md">foreach_tan</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the tangent function operation on each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_tanh/README_en.md">foreach_tanh</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the hyperbolic tangent function operation on each tensor in the input tensor list.</td>
  </tr>
  <tr>
    <td>foreach</td>
    <td><a href="../../foreach/foreach_zero_inplace/README_en.md">foreach_zero_inplace</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Updates the input tensor list in place, setting each tensor in the input tensor list to 0.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/add_row_ranges/README_en.md">add_row_ranges</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>For each row r of matrix x, accumulates the column-wise sum of the row ranges specified by indices in matrix src onto the corresponding row of x.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/apply_top_k_top_p_with_sorted/README_en.md">apply_top_k_top_p_with_sorted</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs top-k and top-p sampling filtering on the original input logits.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/broadcast_gradient_args/README_en.md">broadcast_gradient_args</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Takes two input shapes and outputs two integer vectors. Through broadcasting, determines the dimensions on which each input shape needs to be aggregated during gradient computation.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/bucketize/README_en.md">bucketize</a></td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Computes the bucket index for each element in the input tensor according to the boundaries attribute.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/sparse_fill_empty_rows/README_en.md">sparse_fill_empty_rows</a></td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Fills empty rows of a sparse tensor with default values, and outputs the empty row markers and the mapping from original elements to output positions.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/bucketize_v2/README_en.md">bucketize_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Discretizes the values in a tensor according to given boundaries. Maps each value in the input tensor to the corresponding bucket interval based on the given boundaries, and returns the index of the interval to which the value belongs.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/data_format_dim_map/README_en.md">data_format_dim_map</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>According to the dimension mapping relationship between the source data format and the target data format, converts the input dimension index into the corresponding dimension index in the target format.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/embedding/README_en.md">embedding</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Maps a data set to a vector space and then quantizes the data. The two-dimensional weight tensor of embedding is weight (m+1 rows, n columns). For any input index tensor indices (for example, 1 row and 3 columns), the output out is a tensor of 3 rows and n columns.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/embedding_bag/README_en.md">embedding_bag</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Obtains a set of aggregated numbers from weight according to indices, and then performs max, sum, or mean aggregation on the obtained numbers according to the offset of offsets and the aggregation mode specified by mode. The remaining parameters further refine the control of the computation process.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/embedding_dense_grad/README_en.md">embedding_dense_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the backward computation of Embedding. Accumulates one row of grad corresponding to the same index indices onto out.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/embedding_dense_grad_v2/README_en.md">embedding_dense_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the backward computation of Embedding. Accumulates one row of grad corresponding to the same index indices onto out.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/expand_into_jagged_permute/README_en.md">expand_into_jagged_permute</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Expands the sparse data permutation index from the table dimension to the batch dimension. It applies to the case where sparse features have different batch sizes in different ranks.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/gather_elements/README_en.md">gather_elements</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Gathers elements from input tensor x along the specified dimension dim according to index tensor index to produce output tensor y.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/gather_elements_v2/README_en.md">gather_elements_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Gathers data along the specified dimension dim of the input tensor.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/gather_nd/README_en.md">gather_nd</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Collects data slices into the output tensor out from the input tensors self and indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/gather_v2/README_en.md">gather_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/index/README_en.md">index</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Extracts the data at the corresponding coordinates of the input x according to the indices.</td>
  </tr>
   <tr>
    <td>index</td>
    <td><a href="../../index/index_fill/README_en.md">index_fill</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Along the given axis dim of the input x, replaces the values at the positions specified by indices with value in a non-in-place manner.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/index_check/README_en.md">index_check</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Checks whether the index is out of bounds.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/index_fill_d/README_en.md">index_fill_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Along the given axis dim of the input self, replaces the values at the positions specified by index with value.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/index_put_v2/README_en.md">index_put_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Replaces or accumulates the data at the corresponding coordinates of the input self with the input values according to the index indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/index_put_with_sort/README_en.md">index_put_with_sort</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs a scatter operation. Iterates over the corresponding values according to pos_idx, and accumulates or replaces them at the position of self pointed to by linear_index.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/index_put_with_sort_v2/README_en.md">index_put_with_sort_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs a scatter operation. Iterates over the corresponding values according to pos_idx, and accumulates or replaces them at the position of self pointed to by linear_index.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/index_to_addr/README_en.md">index_to_addr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Generates the address table for each row in a block according to the block index, the original matrix shape, the block shape, and the base address information.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/inplace_add/README_en.md">inplace_add</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Adds the values in v to the corresponding slice of x at the position in dimension 0 specified by indices, and outputs the updated tensor.</td>
  </tr>
  <tr>
    <td>index</td>
    <td>inplace_index_add</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Accumulates updates (optionally scaled by alpha) in-place into var along the specified axis according to indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/inplace_index_add_with_sorted/README_en.md">inplace_index_add_with_sorted</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Multiplies alpha by value, and accumulates the result into the specified axis dimension of the var tensor in the order of sorted_indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/inplace_index_fill/README_en.md">inplace_index_fill</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fills the specified value into the input tensor at the specified dimension dim according to index.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/inplace_scatter_add/README_en.md">inplace_scatter_add</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Adds the values in updates to the first dimension of the input tensor var according to the given indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/inplace_sub/README_en.md">inplace_sub</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Subtracts the values in v from the corresponding slices of x according to the 0th-dimension positions specified by indices, and returns the result through output y.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/inplace_update/README_en.md">inplace_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Updates the values in x with the values in updates according to indices, implementing an in-place update operation.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/kth_value/README_en.md">kth_value</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Returns the k-th smallest value of the input tensor along the specified dimension and its index in the original input.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/linear_index/README_en.md">linear_index</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>An indexing method that maps the element positions of a multidimensional array or matrix to a single integer.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/linear_index_v2/README_en.md">linear_index_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>An indexing method that maps the element positions of a multidimensional array or matrix to a single integer.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/map_index/README_en.md">map_index</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/masked_scatter/README_en.md">masked_scatter</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Copies elements from `source` to the corresponding positions in `selfRef` according to the positions where the elements in the mask tensor are True.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/masked_scatter_with_position/README_en.md">masked_scatter_with_position</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Simulates broadcasting to the shape of x according to the mask tensor. For positions where mask is True, copies the corresponding `updates` to the corresponding positions in the input x. Here, position is the prefix tensor before mask broadcasting.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/matrix_inverse/README_en.md">matrix_inverse</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/median/README_en.md">median</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Returns the median and its index of the input tensor along the specified dimension. When the number of elements is even, the smaller of the two middle values is returned.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/nan_median/README_en.md">nan_median</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Ignores NaN and returns the median and its index of the input tensor along the specified dimension. Returns NaN when all values are NaN.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/non_zero/README_en.md">non_zero</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Finds the positions of non-zero elements in `self`. Let the dimension of self be D and the number of non-zero elements in self be N. The returned `out` has shape N * D, where each column represents the position coordinates of a non-zero element.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/non_zero_with_value/README_en.md">non_zero_with_value</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Finds the non-zero elements in the 2D input x. Returns the values, coordinates, and count of non-zero elements at once with a static max-size. The coordinates use the main order [2, numel], where the first half is the row number and the second half is the column number. The valid length is given by count.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/non_zero_with_value_shape/README_en.md">non_zero_with_value_shape</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Updates the output shapes of `value` and `index` according to the `count` input of `NonZeroWithValue`.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/non_zero_with_value_shape_v2/README_en.md">non_zero_with_value_shape_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Updates the shape of the `value` and `index` outputs according to the `count` input of `NonZeroWithValue`, and verifies that `index` and `count` are INT32.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/quant_update_scatter/README_en.md">quant_update_scatter</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>First performs quantization on updates along the quantAxis axis: quantScales performs scaling on updates, and quantZeroPoints performs offset. Then updates the values in selfRef at the corresponding positions one by one according to the index tensor indices, with the quantized values in updates along the specified axis.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/repeat_interleave/README_en.md">repeat_interleave</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Flattens the tensor self, then repeats it the corresponding number of times in the tensor repeats.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/repeat_interleave_grad/README_en.md">repeat_interleave_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The backward of the RepeatInterleave operator. Performs ReduceSum on the axis dimension of the y_grad tensor according to repeats.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/reverse_v2/README_en.md">reverse_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/arg_max_grad/README_en.md">arg_max_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The backward of ArgMax: writes updates to the positions specified by indices along the specified axis, and keeps the original values of var at the remaining positions.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter/README_en.md">scatter</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Updates the values in the tensor data one by one according to the specified axis and the index tensor indices, with the values in the tensor updates.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_add/README_en.md">scatter_add</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Replaces/accumulates/multiplies the values in tensor src into tensor self one by one along the specified axis and direction according to the corresponding position relationship.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_add_with_axis/README_en.md">scatter_add_with_axis</a></td>
    <td>✓</td>
    <td>×</td>
    <td>×</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Adds elements from updates to var in place at positions selected by indices along the specified axis.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_add_with_sorted/README_en.md">scatter_add_with_sorted</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Replaces/accumulates/multiplies the values in tensor src into tensor self one by one along the specified axis and direction according to the corresponding position relationship.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_div/README_en.md">scatter_div</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the function compatible with tf.scatter_div. Divides updates into var slice by slice by index.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_elements/README_en.md">scatter_elements</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_elements_v2/README_en.md">scatter_elements_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Replaces/accumulates/multiplies the values in tensor src into tensor self one by one along the specified axis and direction according to the corresponding position relationship.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_list/README_en.md">scatter_list</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Applies sparse matrix updates to a variable reference.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_max/README_en.md">scatter_max</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the function compatible with tf.scatter_max. Takes the maximum value of var and updates slice by slice by index.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_max_with_argmax/README_en.md">scatter_max_with_argmax</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the scatter max operation along dimension 0 and records which update each position's maximum value comes from (argmax index).</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_min/README_en.md">scatter_min</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the function compatible with tf.scatter_min. Computes the minimum value between var and updates slice by slice according to the index.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_mul/README_en.md">scatter_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the function compatible with tf.scatter_mul. Multiplies updates into var slice by slice according to the index.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_nd/README_en.md">scatter_nd</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Operator function: copies the data of data to out, and updates the data in out at the specified indices according to updates.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_nd_add/README_en.md">scatter_nd_add</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Operator function: adds the values in updates to var at the positions specified by indices and updates var in place.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_nd_max/README_en.md">scatter_nd_max</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Operator function: computes the maximum value between updates and a single value or slice in a given variable according to indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_nd_min/README_en.md">scatter_nd_min</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Operator function: computes the minimum value between updates and a single value or slice in a given variable according to indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_nd_sub/README_en.md">scatter_nd_sub</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Subtracts the values in updates from var element by element at the index positions specified by indices, and writes the result back to var (in-place).</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_nd_update/README_en.md">scatter_nd_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Operator function: applies updates to a single value or slice of a variable in a given variable according to indices.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/scatter_update/README_en.md">scatter_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/segment_sum/README_en.md">segment_sum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Sums the input tensor by segments according to ordered segment_ids, and outputs the accumulated result of the corresponding elements of all rows in each segment.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/sparse_segment_mean/README_en.md">sparse_segment_mean</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Selects several rows from x according to indices and ordered segment_ids, and averages the rows in the same segment along dimension 0.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/sparse_segment_mean_grad/README_en.md">sparse_segment_mean_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>SparseSegmentMeanGrad is the backward propagation operator of SparseSegmentMean. It is used to compute the gradient of the sparse segment mean operation.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/sparse_segment_sum/README_en.md">sparse_segment_sum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>SparseSegmentSum is used to sum the slices of the input tensor along sparse segments.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/sparse_segment_sum_grad/README_en.md">sparse_segment_sum_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>SparseSegmentSumGrad is the backward propagation operator of SparseSegmentSum. It is used to compute the gradient of the sparse segment sum operation.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/sparse_slice/README_en.md">sparse_slice</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Slices a sparse tensor by start position and size, and outputs the sliced coordinates, values, and dense shape.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/sparse_to_dense/README_en.md">sparse_to_dense</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Converts a sparse representation into a dense tensor.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/tensor_scatter_update/README_en.md">tensor_scatter_update</a></td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Updates the data in updates to the corresponding positions of the input tensor x according to the positions specified by indices, and generates the output tensor y.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/tf_scatter_add/README_en.md">tf_scatter_add</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/top_k_top_p_sample/README_en.md">top_k_top_p_sample</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs topK-topP-sample sampling based on the input word frequency logits, topK/topP sampling parameters, and random sampling weight distribution q. Outputs the maximum word frequency logitsSelectIdx of each batch and the word frequency distribution logitsTopKPSelect after topK-topP sampling.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/top_k_top_p_sample_v2/README_en.md">top_k_top_p_sample_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs topK-topP-minP-sample sampling based on the input word frequency logits, topK/topP/minP sampling parameters, and random sampling weight distribution q. When the input isNeedSampleResult is false, outputs the maximum word frequency logitsSelectIdx of each batch and the word frequency distribution logitsTopKPSelect after topK-topP-minP sampling. When the input isNeedSampleResult is true, outputs the intermediate computation results logitsIdx and logitsSortMasked after topK-topP-minP sampling. logitsSortMasked is the intermediate result of the word frequency logits after topK-topP-minP sampling, and logitsIdx is the corresponding index of logitsSortMasked in logits.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/unique_consecutive/README_en.md">unique_consecutive</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Removes duplicate elements after each element.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/unique_dim/README_en.md">unique_dim</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Deduplicates slices of the input tensor along the specified dimension and outputs unique values, inverse indices, and counts.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/unique_with_counts_and_sorting/README_en.md">unique_with_counts_and_sorting</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Flattens the input tensor and performs global deduplication. Can return the backward index and occurrence count.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/unique_with_counts_ext2/README_en.md">unique_with_counts_ext2</a></td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI CPU</td>
    <td>Deduplicates slices along a dimension in lexicographic order and optionally returns inverse indices and counts.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/where/README_en.md">where</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Finds the positions of non-zero or True elements in tensor `x`. Let the dimension of tensor `x` be D and the number of non-zero elements be N. The returned `y` has shape D * N, where each column represents the position coordinates of a non-zero element.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/binary_cross_entropy/README_en.md">binary_cross_entropy</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the binary cross entropy of x and y.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/binary_cross_entropy_grad/README_en.md">binary_cross_entropy_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the gradient of the binary cross entropy backward propagation.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/chunk_loss/README_en.md">chunk_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses the language-model head linear transform with sparse cross-entropy and returns the gradient with respect to the hidden states.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/chunk_loss_grad/README_en.md">chunk_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the ChunkLoss weight gradient by recomputing vocabulary logits from hidden states, projection weights, and saved forward softmax statistics, and outputs gradWeightOut after normalization and upstream gradient scaling.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/chamfer_distance/README_en.md">chamfer_distance</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the chamfer distance between two sets of 2D points, and outputs the squared Euclidean distance from each point to the nearest point in the other set and the index of the nearest point.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/chamfer_distance_grad/README_en.md">chamfer_distance_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward operator of ChamferDistance. Computes the gradient of the input based on the contribution of the forward input to the output and the initial gradient.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/cross_entropy_loss/README_en.md">cross_entropy_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the cross entropy loss of the input.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/cross_entropy_loss_grad/README_en.md">cross_entropy_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of aclnnCrossEntropyLoss.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/cross_entropy_sum_exp_and_index_logit/README_en.md">cross_entropy_sum_exp_and_index_logit</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fused operator for local CrossEntropy computation in the vocab parallel (Tensor Parallel) use case.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/fused_cross_entropy_loss_with_max_sum/README_en.md">fused_cross_entropy_loss_with_max_sum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Part of the cross-entropy computation module in the vocabulary-parallel scenario. It resolves the memory and compute efficiency issues for extremely large vocabularies. This part computes the loss and softmax results.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/sigmoid_cross_entropy_with_logits/README_en.md">sigmoid_cross_entropy_with_logits</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Function used to compute the cross-entropy loss after Sigmoid activation.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/sigmoid_cross_entropy_with_logits_grad/README_en.md">sigmoid_cross_entropy_with_logits_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient computation of the Sigmoid + binary cross-entropy fusion loss.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/sigmoid_focal_loss_grad/README_en.md">sigmoid_focal_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of Sigmoid Focal Loss with respect to the forward logits.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/cross_v2/README_en.md">cross_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Used to compute the cross product of tensors x1 and x2 along the dimension dim.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/ctc_loss_v2/README_en.md">ctc_loss_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the connectionist temporal classification loss value.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/ctc_loss_v2_grad/README_en.md">ctc_loss_v2_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of ctcLoss. Computes the loss gradient of CTC.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/cosine_embedding_loss/README_en.md">cosine_embedding_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the cosine embedding loss from two input tensors and the target label. Supports none, sum, and mean reduction methods.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/ctc_loss_v3/README_en.md">ctc_loss_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the loss between a continuous (unsegmented) time series and a target sequence.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/ctc_loss_v3_grad/README_en.md">ctc_loss_v3_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the backward of the loss between a continuous (unsegmented) time series and a target sequence.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/inplace_cross_entropy_sum_exp_and_index_logit/README_en.md">inplace_cross_entropy_sum_exp_and_index_logit</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>A fused operator for local CrossEntropy computation in the vocab parallel (Tensor Parallel) use case (in-place update version).</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/kl_div_loss_grad/README_en.md">kl_div_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/kl_div_target_loss_grad/README_en.md">kl_div_target_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs the target backward computation of KL divergence.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/l1_loss_grad/README_en.md">l1_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/logit/README_en.md">logit</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator is a mathematical operation that converts a probability to log-odds. It is commonly used for the inverse transform of probability values. It converts a probability value between 0 and 1 into a real value.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/logit_grad/README_en.md">logit_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of aclnnLogit.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/l2_loss/README_en.md">l2_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes half the sum of squares of all elements in the input, that is, the L2 regularization loss.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/lp_loss/README_en.md">lp_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For contribution guidelines, see <a href="../../CONTRIBUTING_en.md">Contribution Guide</a>.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/mse_loss/README_en.md">mse_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the mean squared error between each element in the input and the target.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/mse_loss_grad/README_en.md">mse_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of the mean squared error function aclnnMseLoss.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/mse_loss_grad_v2/README_en.md">mse_loss_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of the mean squared error loss with respect to the prediction self. Supports broadcasting of the three inputs gradOutput, self, and target.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/mse_loss_v2/README_en.md">mse_loss_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the mean squared error between each element in input x and target y.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/multilabel_margin_loss/README_en.md">multilabel_margin_loss</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the margin loss for multi-label classification.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/nll_loss/README_en.md">nll_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/nll_loss_grad/README_en.md">nll_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/poisson_nll_loss/README_en.md">poisson_nll_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the Poisson negative log likelihood loss, commonly used for count data regression.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/sigmoid_cross_entropy_with_logits_grad_v2/README_en.md">sigmoid_cross_entropy_with_logits_grad_v2</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/sigmoid_cross_entropy_with_logits_v2/README_en.md">sigmoid_cross_entropy_with_logits_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the BCELoss between the input logits and the target labels.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/sigmoid_focal_loss/README_en.md">sigmoid_focal_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the sigmoid binary classification loss with class balancing and hard-sample focusing factors. Supports none, sum, and mean reduction.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/smooth_l1_loss_grad/README_en.md">smooth_l1_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the backward propagation gradient of SmoothL1Loss.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/smooth_l1_loss/README_en.md">smooth_l1_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the smooth L1 loss between the predicted values and the label values (element-wise, without reduction).</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/smooth_l1_loss_grad_v2/README_en.md">smooth_l1_loss_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/smooth_l1_loss_v2/README_en.md">smooth_l1_loss_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the SmoothL1 loss function.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/soft_margin_loss/README_en.md">soft_margin_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the binary classification logistic loss function of the input self and the target target.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/soft_margin_loss_grad/README_en.md">soft_margin_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the gradient value of the backward propagation of soft_margin_loss.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/softmax_focal_loss/README_en.md">softmax_focal_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the Softmax Focal Loss in multi-classification use cases. A modulation factor is introduced on the basis of cross entropy to reduce the loss weight of easy samples.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/softmax_focal_loss_grad/README_en.md">softmax_focal_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the gradient value of the backward propagation of softmax_focal_loss.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/softmax_cross_entropy_loss/README_en.md">softmax_cross_entropy_loss</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the categorical cross entropy loss.</td>
  </tr>
  <tr>
    <td>loss</td>
    <td><a href="../../loss/sparse_softmax_cross_entropy_with_logits/README_en.md">sparse_softmax_cross_entropy_with_logits</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Used to compute the Softmax cross-entropy loss in sparse label scenarios, and simultaneously output the gradient required for backward propagation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/addmv/README_en.md">addmv</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/batch_mat_mul_v3/README_en.md">batch_mat_mul_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the batched matrix multiplication computation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/batch_matmul_quant/README_en.md">batch_matmul_quant</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs matrix multiplication quantization where the input tensor dtype is float16 and the output dtype is int8.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/confidence_head_fused/README_en.md">confidence_head_fused</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Fuses feature concatenation, matrix-vector multiplication, optional bias, temperature scaling, truncation, and Sigmoid to output the confidence of each row.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/convert_weight_to_int4_pack/README_en.md">convert_weight_to_int4_pack</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/dual_level_quant_batch_matmul/README_en.md">dual_level_quant_batch_matmul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the two-level quantized mxfp4 matrix multiplication computation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/fused_linear_cross_entropy_loss_grad/README_en.md">fused_linear_cross_entropy_loss_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Gradient computation implementation for cross-entropy loss in vocabulary-parallel scenarios.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/fused_linear_online_max_sum/README_en.md">fused_linear_online_max_sum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implementation functionally equivalent to Megatron's matmul and fused_vocab_parallel_cross_entropy.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/fused_mat_mul/README_en.md">fused_mat_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fusion of matrix multiplication and general vector computation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/fused_quant_mat_mul/README_en.md">fused_quant_mat_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fusion of quantized matrix multiplication and general vector computation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/gemm/README_en.md">gemm</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/gemm_v2/README_en.md">gemm_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes α times the product of A and B, then adds β times input C.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/gemm_v3/README_en.md">gemm_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes α times the product of A and B, then adds β times input C.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/gemm_syrk/README_en.md">gemm_syrk</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes α times the product of A and the transpose of A, then adds β times input C, and updates the symmetric matrix C in place.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/gemm_symm/README_en.md">gemm_symm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Symmetric matrix multiply with isInplace selecting output-symmetric (writes independent output Y) or input-symmetric (updates C in place) mode.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/mat_mul_v3/README_en.md">mat_mul_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes general matrix multiplication computation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/matmul_compress/README_en.md">matmul_compress</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Completes lossless decompression and matrix multiplication computation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/matmul_emu_split_weight/README_en.md">matmul_emu_split_weight</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Uses dual-path BF16 GEMM fusion to simulate FP32-precision matrix multiplication. Offline, the FP32 weight is split into high-order BF16 and low-order residual BF16. In the inference phase, two BF16 GEMMs are executed and linearly combined. The activation remains BF16 throughout, and both matrix multiplications run on the Cube.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/matmul_v2_compress_dequant/README_en.md">matmul_v2_compress_dequant</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Completes lossless decompression, matrix multiplication, and dequantization computation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/mv/README_en.md">mv</a></td>
    <td>✗</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/quant_batch_matmul_v3/README_en.md">quant_batch_matmul_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes quantized matrix multiplication computation. The minimum supported input dimension is 2, and the maximum is 6.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/quant_batch_matmul_v4/README_en.md">quant_batch_matmul_v4</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes quantized matrix multiplication computation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/quant_batch_matmul_inplace_add/README_en.md">quant_batch_matmul_inplace_add</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Completes quantized matrix multiplication computation and in-place accumulation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/quant_matmul/README_en.md">quant_matmul</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Completes quantized matrix multiplication computation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/quant_matmul_dequant/README_en.md">quant_matmul_dequant</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Completes quantized matrix multiplication computation, then performs dequantization.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/quant_matmul_activation_quant/README_en.md">quant_matmul_activation_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes quantized matrix multiplication, then computes GELU, SwiGLU, or SiLU activation, and finally performs dynamic MX quantization.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/quant_matmul_reduce_sum/README_en.md">quant_matmul_reduce_sum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes quantized grouped matrix computation, then sums the matrix computation results of all groups and outputs the result.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/rotate_quant/README_en.md">rotate_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs rotation transformation on tensor x, then performs an optional clamp operation, and finally performs symmetric dynamic quantization (target data type int8 or quint4x2) or MX quantization (target data type FLOAT4 or FLOAT8). Supports grouped quantization on the input x.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/sparse_tensor_dense_mat_mul/README_en.md">sparse_tensor_dense_mat_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes multiplication of sparse matrix x1 by dense matrix x2, where x1 is expressed by three tensors x1_indices, x1_values, and x1_shape, and x2 is a rank-2 tensor (a matrix) passed directly.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/sparse4to2quant_matmul/README_en.md">sparse4to2quant_matmul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Completes sparse 4:2 quantized matrix multiplication computation.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/transpose_batch_mat_mul/README_en.md">transpose_batch_mat_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the matrix multiplication computation of tensor x1 and tensor x2. Only three-dimensional tensors are supported. Tensors support transposition, and the transposition sequence changes according to the input sequence. permX1 represents the transposition sequence of tensor x1, and permX2 represents the transposition sequence of tensor x2. The dimension with sequence value 0 is the batch dimension, and matrix multiplication is performed on the other two dimensions.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/transpose_quant_batch_mat_mul/README_en.md">transpose_quant_batch_mat_mul</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the quantized matrix multiplication computation of tensor x1 and tensor x2. Only three-dimensional tensors are supported. Tensors support transposition, and the transposition sequence changes according to the input sequence. permX1 represents the transposition sequence of tensor x1, and permX2 represents the transposition sequence of tensor x2. The dimension with sequence value 0 is the batch dimension, and matrix multiplication is performed on the other two dimensions.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/weight_quant_batch_matmul/README_en.md">weight_quant_batch_matmul</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Completes a matrix multiplication computation with pseudo-quantized input, and implements quantization computation for the output.</td>
  </tr>
  <tr>
    <td>matmul</td>
    <td><a href="../../matmul/weight_quant_batch_matmul_v2/README_en.md">weight_quant_batch_matmul_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes a matrix multiplication computation with pseudo-quantized input, and implements quantization computation for the output.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/ada_layer_norm/README_en.md">ada_layer_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>The AdaLayerNorm operator fuses LayerNorm with the downstream Add and Mul, and adjusts the normalization process through the adaptive parameters scale and shift.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/ada_layer_norm_grad/README_en.md">ada_layer_norm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of AdaLayerNormV2. Used to compute the gradient of the input tensor, so as to update model parameters during backward propagation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/ada_layer_norm_quant/README_en.md">ada_layer_norm_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>The AdaLayerNormQuant operator fuses AdaLayerNorm with the downstream quantization (currently only DynamicQuant is supported). This operator is mainly used to perform the quantization operation of adaptive layer normalization, that is, to normalize the input data and quantize it into low-precision integers, so as to improve computation efficiency and reduce memory usage.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/ada_layer_norm_v2/README_en.md">ada_layer_norm_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>The AdaLayerNormV2 operator fuses LayerNorm with the downstream Add and Mul, and adjusts the normalization process through the adaptive parameters scale and shift. Compared to the AdaLayerNorm operator, the output adds two parameters (the mean of the input and the reciprocal of the standard deviation of the input); the supported data types of weight and bias add corresponding constraints.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_layer_norm/README_en.md">add_layer_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the AddLayerNorm function.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_layer_norm_grad/README_en.md">add_layer_norm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>LayerNorm is a normalization method that normalizes the input data of a network layer to a distribution with a mean of 0 and a variance of 1. The LayerNormGrad operator is a key operator used in the backward propagation phase of deep learning, mainly used to compute the gradient of the LayerNorm operation. The AddLayerNormGrad operator fuses Add and LayerNormGrad together to reduce load-in and load-out operations.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_layer_norm_quant/README_en.md">add_layer_norm_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The LayerNorm operator is a normalization operation commonly used in large models. The AddLayerNormQuant operator fuses the Add operator before LayerNorm and the normalized output of LayerNorm to one or two downstream quantization operators together to reduce load-in and load-out operations.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_layer_norm_quant_v2/README_en.md">add_layer_norm_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>The LayerNorm operator is a normalization operation commonly used in large models. The AddLayerNormQuantV2 operator fuses the Add operator before LayerNorm and the normalized output of LayerNorm to one or two downstream quantization operators together to reduce load-in and load-out operations.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_rms_norm/README_en.md">add_rms_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The RmsNorm operator is a normalization operation commonly used in large models. Compared to the LayerNorm operator, it removes the mean subtraction part. The AddRmsNorm operator fuses the Add operator before RmsNorm together to reduce load-in and load-out operations.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_rms_norm_cast/README_en.md">add_rms_norm_cast</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The RmsNorm operator is a normalization operation commonly used in large models. The AddRmsNormCast operator fuses the Cast operator after AddRmsNorm together to reduce load-in and load-out operations.</td>
  </tr>
    <tr>
    <td>norm</td>
    <td><a href="../../norm/add_rms_norm_dynamic_mx_quant/README_en.md">add_rms_norm_dynamic_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The RmsNorm operator is a normalization operation commonly used in large models. Compared to the LayerNorm operator, it removes the mean subtraction part. The DynamicMxQuant operator performs dynamic MX quantization on the tail axis grouped by blocksize. The AddRmsNormDynamicMxQuant operator fuses the Add operator before RmsNorm and the DynamicMxQuant operator that receives the normalized output of RmsNorm together, reducing load-in and load-out operations. This operator supports the optional input beta (bias term) and x3 (three-way residual addition), and optionally outputs the reciprocal of the standard deviation rstd.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_rms_norm_dynamic_quant/README_en.md">add_rms_norm_dynamic_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The RmsNorm operator is a normalization operation commonly used in large models. Compared to the LayerNorm operator, it removes the mean subtraction part. The DynamicQuant operator performs symmetric dynamic quantization on the input tensor. The AddRmsNormDynamicQuant operator fuses the Add operator before RmsNorm and one or two DynamicQuant operators that receive the normalized output of RmsNorm together, reducing load-in and load-out operations.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_rms_norm_dynamic_quant_v2/README_en.md">add_rms_norm_dynamic_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The RmsNorm operator is a normalization operation commonly used in large models. Compared to the LayerNorm operator, it removes the mean subtraction part. The DynamicQuant operator performs symmetric dynamic quantization on the input tensor. The AddRmsNormDynamicQuantV2 operator fuses the Add operator before RmsNorm and one or two DynamicQuant operators that receive the normalized output of RmsNorm together, reducing load-in and load-out operations. Compared to AddRmsNormDynamicQuant, the AddRmsNormDynamicQuantV2 operator adds two outputs of the RmsNorm normalization result: y3 is the output of the RmsNorm result converted to the FLOAT32 type, that is, yFP32 in the formula, and y4 is the output of the RmsNorm result retaining the original input data type, that is, y in the formula.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_rms_norm_hi_f4_quant/README_en.md">add_rms_norm_hi_f4_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The RmsNorm operator is a normalization operation commonly used in large models. Compared to the LayerNorm operator, it removes the mean subtraction. The AddRmsNormHiF4Quant operator fuses the Add operator before RmsNorm, RmsNorm normalization, and HiF4 quantization to reduce data move-in and move-out.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_rms_norm_quant/README_en.md">add_rms_norm_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNorm is a standardization operation commonly used in large models. Compared to LayerNorm, it removes the mean subtraction part. The AddRmsNormQuant operator fuses the Add operator before RmsNorm and one or two Quantize operators that receive the normalized output of RmsNorm together, reducing load-in and load-out operations.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/add_rms_norm_quant_v2/README_en.md">add_rms_norm_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>RmsNorm is a standardization operation commonly used in large models. Compared to LayerNorm, it removes the mean subtraction part. The AddRmsNormQuant operator fuses the Add operator before RmsNorm and one or two Quantize operators that receive the normalized output of RmsNorm together, reducing load-in and load-out operations. Compared to AddRmsNormQuant, the AddRmsNormQuantV2 operator adds the bias parameter during the RmsNorm computation process, that is, `bias` in the formula.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm/README_en.md">batch_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs batch normalization on a batch of data. The statistics of the normalized data are 0 mean and 1 standard deviation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm_ext2/README_en.md">batch_norm_ext2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Batch normalization compatible with the TensorFlow operator fused_batch_norm_v2. Accepts 4D NCHW/NHWC input and outputs y and statistics.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm_elemt/README_en.md">batch_norm_elemt</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm_grad/README_en.md">batch_norm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the backward propagation gradient of BatchNorm. Outputs the input gradient, scale gradient, offset gradient, and auxiliary outputs; called in graph mode.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm_grad_v3/README_en.md">batch_norm_grad_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Batch normalization backward propagation operator. Provides the Ascend C implementation and the ACLNN API.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm_v3/README_en.md">batch_norm_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs batch normalization on a batch of data. The statistics of the normalized data are 0 mean and 1 standard deviation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm3_d/README_en.md">batch_norm3d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Executes BatchNorm3D training/inference computation for the 5D input tensor. Outputs the batch mean, batch variance, and auxiliary statistics.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm3_d_grad/README_en.md">batch_norm3d_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the backward propagation gradient of BatchNorm3D. Outputs the input gradient, scale gradient, offset gradient, and auxiliary outputs.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/batch_norm_grad_ext2/README_en.md">batch_norm_grad_ext2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the backward propagation gradient of BatchNorm. Outputs the input gradient, scale gradient, offset gradient, and auxiliary outputs.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_infer/README_en.md">bn_infer</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>In the inference use case, performs batch normalization for the input tensor using the given mean and variance. The output has the same shape as the input.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_infer_grad/README_en.md">bn_infer_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the backward gradient of the input in Batch Normalization inference mode.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_inference/README_en.md">bn_inference</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Executes Batch Normalization inference. Computes the folding coefficients based on the mean, variance, and momentum, and performs normalization and optional affine transformation on the input.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_training_reduce/README_en.md">bn_training_reduce</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs reduction over the N, H, and W axes of a four-dimensional NCHW input, and outputs the sum of elements and the sum of squares for each channel.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_training_update/README_en.md">bn_training_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>×</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The update phase of the batch normalization training forward pass (including moving average update). Given the per-channel sum/square_sum produced by BNTrainingReduce, it performs batch normalization affine transformation on the input x with the scale factor and offset, and outputs the normalization result y. It also updates the running mean/variance with the factor weight, and outputs the batch statistics batch_mean/batch_variance (biased variance). Used together with BNTrainingReduce.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_training_update_v2/README_en.md">bn_training_update_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>×</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The update phase of the batch normalization training forward pass. Given the per-channel sum/square_sum produced by BNTrainingReduce, it performs batch normalization affine transformation on the input x with the scale factor and offset, outputs the normalization result y, and outputs the batch statistics batch_mean/batch_variance. Applies to use cases without moving average update. Used together with BNTrainingReduce.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_training_update_v3/README_en.md">bn_training_update_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>×</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The update phase of the batch normalization training forward pass. Given the per-channel sum/square_sum produced by BNTrainingReduce, it performs batch normalization affine transformation on the input x with the scale factor and offset, and outputs the normalization result y. It also outputs the batch statistics batch_mean/batch_variance (unbiased estimate) and the intermediate values reserve_1 (save_mean)/reserve_2 (save_variance, biased variance) used for backward propagation. Applies to use cases without moving average update. Used together with BNTrainingReduce.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn3d_training_reduce/README_en.md">bn3d_training_reduce</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The reduction phase of the three-dimensional batch normalization training forward pass. Computes the sum and the sum of squares across the N dimension and all spatial dimensions, keeping only the C dimension.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn3_d_training_update/README_en.md">bn3_d_training_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The BN3DTrainingUpdate operator is used in the update phase of the 3D BatchNorm training process. It performs batch normalization on the input using the per-channel sum and square_sum produced by the preceding operator, outputs the normalization result y, and updates running mean and running variance with factor as the EMA weight.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_training_reduce_grad/README_en.md">bn_training_reduce_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>×</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The reduce-grad phase of batch normalization training backward. Given the upper-layer gradient grads, the forward input x, the per-channel statistics diff_scale/diff_offset produced by BNTrainingUpdateGrad, and scale/batch_mean/batch_variance, it computes the gradient y passed back to x. This operator is generated by FusedBatchNormGrad fusion expansion in the GE graph and is used together with BNTrainingUpdateGrad.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn_training_update_grad/README_en.md">bn_training_update_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>×</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The update phase of batch normalization training backward. Given the backward gradient grads, the forward input x, and the per-channel statistics batch_mean/batch_variance, it computes the gradients diff_scale/diff_offset (fp32) of the scaling factor and bias. It is used together with BNTrainingUpdate.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn3_d_training_reduce_grad/README_en.md">bn3_d_training_reduce_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the final gradient of 3D Batch Normalization training backward: combines the gradient of the loss with respect to the BN output and the per-channel statistics into the gradient of the loss with respect to the input x. Supports NCDHW/NDHWC layouts.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/bn3d_training_update_grad/README_en.md">bn3d_training_update_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Per-channel parameter gradient reduction of 3D Batch Normalization training backward. Given the backward gradient grads, the forward input x, and the per-channel statistics batch_mean/batch_variance, it reduces along the batch and spatial dimensions to obtain the gradients diff_scale/diff_offset (fp32) of the scaling factor and bias. Supports NCDHW/NCHW/NHWC layouts. It is used together with BN3DTrainingUpdate.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/in_training_reduce_v2/README_en.md">in_training_reduce_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The first step of data normalization. Keeps the N and C dimensions of the data and computes the sum and square sum over the spatial dimensions.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/in_training_update_v2/README_en.md">in_training_update_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Instance normalization training update operator. Computes instance statistics from the sum and square_sum output by the preceding stage, normalizes x, and optionally performs gamma/beta affine transformation and running statistic update.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/in_training_update_grad_gamma_beta/README_en.md">in_training_update_grad_gamma_beta</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The second phase of InstanceNorm training backward. Sums res_gamma and res_beta along axis 0 respectively and keeps the reduced axis to obtain pd_gamma and pd_beta.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/in_training_reduce_grad/README_en.md">in_training_reduce_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Gradient computation of the reduce phase in the backward propagation of InstanceNorm training. Computes the gradient pd_x of the input x according to the upstream gradient dy, the forward input x, the reduction statistics (mean/variance), and res_gamma/res_beta.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/centralization/README_en.md">centralization</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the mean of the input tensor along the specified axis and subtracts it element-wise from the corresponding input elements. The output keeps the same shape and data type as the input.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/deep_norm/README_en.md">deep_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs deep normalization on the elements of the input tensor x. Computes its mean and standard deviation, and normalizes each element to an output tensor with zero mean and unit variance.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/deep_norm_grad/README_en.md">deep_norm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of DeepNorm. Completes the gradient computation of tensor x, tensor gx, and tensor gamma, and the sum computation of tensor dy.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/dua_quantize_add_layer_norm/README_en.md">dua_quantize_add_layer_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>DuaQuantizeAddLayerNorm is a complex computation that combines quantization, addition, and layer normalization.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/euclidean_norm/README_en.md">euclidean_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The EuclideanNorm operator is the implementation of the Euclidean norm.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/gemma_rms_norm/README_en.md">gemma_rms_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The GemmaRmsNorm operator is a normalization operation commonly used in large models. Compared to the RmsNorm operator, it performs a +1 operation on gamma during computation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/gn_training_reduce/README_en.md">gn_training_reduce</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>GNTrainingReduce is the statistics reduction operator for the GroupNorm training forward pass. It groups the channel dimension of input x by num_groups, computes the two raw moments Σx and Σx² within each group, and outputs them as fp32. It is used in pairs with the companion operator GNTrainingUpdate.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/gn_training_update/README_en.md">gn_training_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>GNTrainingUpdate is the fused operator for the GroupNorm training forward update. It consumes the in-group sum/square_sum from GNTrainingReduce to compute the mean and variance, normalizes x with optional affine transformation, and outputs batch_mean/batch_variance as a bypass.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/group_norm/README_en.md">group_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>GroupNorm divides the channel axis of the input into multiple groups and computes the population mean and population variance independently for each sample and each group.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/group_norm_grad/README_en.md">group_norm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>GroupNorm computes the group normalization result, the mean, and the reciprocal of the standard deviation of the input tensor. This operator is the backward computation of GroupNorm. It computes the gradient of the input tensor to update model parameters during backward propagation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/group_norm_silu_quant/README_en.md">group_norm_silu_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Computes the group normalization of the input self, the mean meanOut, the reciprocal of the standard deviation rstdOut, and the quantization result out of the silu output.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/group_norm_silu/README_en.md">group_norm_silu</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the group normalization result out of the input self, the mean meanOut, the reciprocal of the standard deviation rstdOut, and the silu output.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/group_norm_swish/README_en.md">group_norm_swish</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the group normalization result out of the input x, the mean meanOut, the reciprocal of the standard deviation rstdOut, and the swish output.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/group_norm_swish_grad/README_en.md">group_norm_swish_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward operation of aclnnGroupNormSwish.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/group_norm_v2/README_en.md">group_norm_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the group normalization result out, the mean meanOut, and the reciprocal of the standard deviation rstdOut for the input x.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/inplace_add_layer_norm/README_en.md">inplace_add_layer_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>An algorithm that combines in-place addition and layer normalization. The output parameters `x1` (corresponding to `y` in the formula) and `x2` (corresponding to `x` in the formula) reuse the input addresses of the input parameters `x1` and `x2` to implement the InplaceAddLayerNorm function.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/inplace_add_rms_norm/README_en.md">inplace_add_rms_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The RmsNorm operator is a normalization operation commonly used in large models. Compared to the LayerNorm operator, it removes the mean subtraction part. The AddRmsNorm operator fuses the Add operator before RmsNorm to reduce load-in and load-out operations. InplaceAddRmsNorm is an operation that combines in-place addition and RMS normalization.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/in_infer_v2/README_en.md">in_infer_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>×</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Instance normalization inference operator. Given the statistics mean/variance for each (N, C), it normalizes the input x and optionally applies gamma/beta affine transformation, while passing mean/variance through to the batch_mean/batch_variance outputs. Compared to InstanceNorm, this operator does not compute statistics internally but directly uses externally given values, and is commonly used in graph fusion use cases.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/instance_norm/README_en.md">instance_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the Instance Normalization operation. Compared to the BatchNorm operator, InstanceNorm normalizes each sample instance rather than the entire batch, which makes this function more suitable for processing data such as images.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/instance_norm_v3/README_en.md">instance_norm_v3</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/layer_norm/README_en.md">layer_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs normalization computation with a mean of 0 and a standard deviation of 1 on the specified layer.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/layer_norm_grad/README_en.md">layer_norm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of LayerNorm. Used to compute the gradient of the input tensor to update model parameters during backward propagation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/layer_norm_grad_v3/README_en.md">layer_norm_grad_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of LayerNormV4. Used to compute the gradient of the input tensor to update model parameters during backward propagation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/layer_norm_quant/README_en.md">layer_norm_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>The operator fuses the LayerNorm normalized output with the downstream quantization operator to reduce load-in and load-out operations.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/layer_norm_v3/README_en.md">layer_norm_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs normalization computation with a mean of 0 and a standard deviation of 1 on the specified layer.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/layer_norm_v4/README_en.md">layer_norm_v4</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs normalization computation with a mean of 0 and a standard deviation of 1 on the specified layer.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/lp_norm_v2/README_en.md">lp_norm_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
     <td>Returns the matrix norm or vector norm of the given tensor.</td>
   </tr>
   <tr>
     <td>norm</td>
     <td><a href="../../norm/lp_norm_update_v2/README_en.md">lp_norm_update_v2</a></td>
     <td>✓</td>
     <td>✓</td>
     <td>×</td>
     <td>✓</td>
     <td>AI Core</td>
     <td>Update-phase operator for two-step Lp norm computation. Computes y = max(x^(1/p), epsilon).</td>
   </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/lp_norm_reduce/README_en.md">lp_norm_reduce</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Reduction phase of Lp norm computation. Performs count, sum, power sum, maximum, or minimum reduction on |x| along axes, without the 1/p root.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/lp_norm_update/README_en.md">lp_norm_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the "p-th root" step of the Lp norm. Outputs y = max(x^(1/p), eps_eff). Supports only GEIR graph mode calls.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/masked_softmax_with_rel_pos_bias/README_en.md">masked_softmax_with_rel_pos_bias</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Replaces the softmax computation part that uses window attention in swinTransformer.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/multi_add_rms_norm_dynamic_quant/README_en.md">multi_add_rms_norm_dynamic_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNorm is a normalization operation commonly used in large models. DynamicQuant performs symmetric dynamic quantization on the input tensor. MultiAddRmsNormDynamicQuant fuses the n Add operators before RmsNorm with the DynamicQuant operator that receives the normalized output of RmsNorm, to reduce load-in and load-out operations (n supports 0 to 4).
    </td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/mvn_v2/README_en.md">mvn_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Mean-variance normalization operator. Computes the mean and standard deviation of the input tensor along the specified axes, and performs y = (x - mean) / (std + eps) normalization.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/quantize_add_layer_norm/README_en.md">quantize_add_layer_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>An operation that combines quantization, addition, and layer normalization.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/quantized_batch_norm/README_en.md">quantized_batch_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs dequantization on the input tensor, then performs normalization based on the input weight, bias, and epsilon, and finally performs quantization based on the input outputScale and outputZeroPoint.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/renorm/README_en.md">renorm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Returns a tensor where each sub-tensor of the input tensor self along dimension dim is normalized so that the p-norm of the sub-tensor is below the maxnorm value.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm/README_en.md">rms_norm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The RmsNorm operator is a normalization operation commonly used in large models. Compared to the LayerNorm operator, it removes the mean subtraction part.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm_grad/README_en.md">rms_norm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward computation of RmsNorm. Used to compute the gradient of RmsNorm, that is, to compute the gradient of the input tensor during backward propagation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/in_training_update_grad/README_en.md">in_training_update_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>First phase of the InstanceNorm training backward pass. Reduces over the spatial dimensions, computes res_gamma=Σ(dy·x_norm) and res_beta=Σdy, and retains the per-(N,C) partial sums.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/instance_norm_grad/README_en.md">instance_norm_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward computation of InstanceNorm. Computes the gradients pd_x, pd_gamma, and pd_beta of the input x, scaling gamma, and offset beta.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/l2_normalize/README_en.md">l2_normalize</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes L2 normalization of the input tensor along the specified axis. The output shape and data type are the same as the input.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/l2_normalize_grad/README_en.md">l2_normalize_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward computation of L2Normalize. Computes the gradient dx of the input x.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm_grad_quant/README_en.md">rms_norm_grad_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>RmsNormGrad computes the gradient of RmsNorm, that is, it computes the gradient of the input tensor during backward propagation. The RmsNormGradQuant operator fuses RmsNormGrad and Quantize. After RmsNormGrad computes dx, it performs the quant computation to reduce load-in and load-out operations.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm_hi_f4_quant/README_en.md">rms_norm_hi_f4_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The RmsNorm operator is a normalization operation commonly used in large models. Compared to the LayerNorm operator, it removes the mean subtraction. The RmsNormHiF4Quant operator fuses RmsNorm normalization and HiF4 quantization to reduce data move-in and move-out.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm_quant/README_en.md">rms_norm_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>The RmsNorm operator is a standardization operation commonly used in large models. Compared to the LayerNorm operator, it removes the mean subtraction part. The RmsNormQuant operator fuses the RmsNorm operator and the Quantize operator after RmsNorm to reduce load-in and load-out operations.</td>
  </tr>
    <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm_quant_v2/README_en.md">rms_norm_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The RmsNorm operator is a standardization operation commonly used in large models. Compared to the LayerNorm operator, it removes the mean subtraction part. The RmsNormQuantV2 operator fuses the RmsNorm operator and one or two Quantize operators that receive the normalized output of RmsNorm, to reduce load-in and load-out operations.</td>
  </tr>
    <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm_quant_v3/README_en.md">rms_norm_quant_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The RmsNorm operator is a standardization operation commonly used in large models. Compared to the LayerNorm operator, it removes the mean subtraction part. The RmsNormQuantV3 operator fuses the RmsNorm operator and one or two Quantize operators that receive the normalized output of RmsNorm, to reduce load-in and load-out operations. It also adds the Rstd output based on the RmsNormQuantV2 operator.</td>
  </tr>
    <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm_dynamic_mx_quant/README_en.md">rms_norm_dynamic_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The RmsNorm operator is a normalization operation commonly used in large models. Compared to the LayerNorm operator, it removes the mean subtraction part. The DynamicMxQuant operator performs dynamic MX quantization by grouping along the last axis by blocksize. The RmsNormDynamicMxQuant operator fuses the DynamicMxQuant operator that receives the normalized output of RmsNorm, to reduce load-in and load-out operations.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/rms_norm_dynamic_quant/README_en.md">rms_norm_dynamic_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The RmsNorm operator is a normalization operation commonly used in large models. Compared to the LayerNorm operator, it removes the mean subtraction part. The DynamicQuant operator performs symmetric dynamic quantization on the input tensor. The RmsNormDynamicQuant operator fuses RmsNorm normalization and DynamicQuant dynamic quantization to reduce load-in and load-out operations.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/sync_batch_norm_backward_elemt/README_en.md">sync_batch_norm_backward_elemt</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The SyncBatchNormBackwardElemt operator computes the element-wise gradient of the input tensor to update model parameters during backward propagation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/sync_batch_norm_backward_reduce/README_en.md">sync_batch_norm_backward_reduce</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>SyncBatchNormBackwardReduce computes the weight gradient gradWeight and the intermediate value sumDyXmu required for the BatchNorm operation during backward propagation.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/sync_batch_norm_gather_stats/README_en.md">sync_batch_norm_gather_stats</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The SyncBatchNormGatherStats operator collects the mean and variance from all devices and updates the global mean and variance.</td>
  </tr>
    <tr>
    <td>norm</td>
    <td><a href="../../norm/sync_batch_norm_gather_stats_fused/README_en.md">sync_batch_norm_gather_stats_fused</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>The SyncBatchNormGatherStatsFused operator computes the global mean and the reciprocal of the global standard deviation during BatchNormTraining, and updates the global variance.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/sync_batch_norm_gather_stats_with_counts/README_en.md">sync_batch_norm_gather_stats_with_counts</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/sync_bn_training_update/README_en.md">sync_bn_training_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The SyncBNTrainingUpdate operator updates the global mean during BatchNormTraining.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/advance_step/README_en.md">advance_step</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>vLLM is a high-performance LLM inference and serving framework focused on optimizing the inference efficiency of large-scale language models. Its core features include PageAttention and efficient memory management. The advance_step operator advances the inference step. In each generation step, it updates the model state and generates new inputTokens, inputPositions, seqLens, and slotMapping to improve vLLM inference efficiency.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adadelta/README_en.md">apply_adadelta</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Executes a single-step parameter update of the Adadelta optimizer. According to the current gradient, the accumulated squared gradient accum, and the accumulated squared update accum_update, it updates the weight parameter var, accum, and accum_update in place.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adam_w_quant/README_en.md">apply_adam_w_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Dequantizes the optimizer inputs m and v by qmap, performs the AdamW parameter update, then takes the absmax of the updated results per block and quantizes them.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_came_part1/README_en.md">apply_came_part1</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the row, column, and global statistics of the first phase of the CAME optimizer.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_came_part3/README_en.md">apply_came_part3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the first-moment update and the row, column, and global statistics of the third phase of the CAME optimizer.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_adadelta/README_en.md">inplace_apply_adadelta</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the three-output in-place parameter update of the Adadelta optimizer. Based on the current gradient, the accumulated squared gradient accum, and the accumulated squared update accum_update, it updates the weight parameter var and accum and accum_update in place through three explicit in-place output ports.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_adagrad_da/README_en.md">inplace_apply_adagrad_da</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the core update operation of the Adagrad Dual Averaging optimizer for parameter update in deep learning model training.</td>
  </tr>
   <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_adagrad_v2/README_en.md">inplace_apply_adagrad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the single-step parameter update of the Adagrad V2 optimizer. Updates the weight parameter var and the gradient accumulator accum in place.</td>
   </tr>
   <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_adam_with_amsgrad/README_en.md">inplace_apply_adam_with_amsgrad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the in-place parameter update of the Adam optimizer with AMSGrad correction. Updates the weight parameter var and the four state tensors in place: the first moment m, the second moment v, and the historical maximum of the second moment vhat.</td>
   </tr>
   <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_ftrl_v2/README_en.md">inplace_apply_ftrl_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the single-step parameter update of the FTRL-Proximal online learning optimization algorithm. Updates the three state tensors var, accum, and linear in place.</td>
   </tr>
   <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_ftrl/README_en.md">inplace_apply_ftrl</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the single-step parameter update of the FTRL-Proximal optimizer, updating the var, accum, and linear states in place.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_proximal_adagrad/README_en.md">inplace_apply_proximal_adagrad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>The in-place dual-output version of ApplyProximalAdagrad. It explicitly exposes both var and accum as output ports (in-place alias), fully reflecting the in-place update semantics of the Proximal Adagrad algorithm. It corresponds to the ApplyProximalAdagrad API of TensorFlow.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_add_sign/README_en.md">inplace_apply_add_sign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the in-place parameter update of the AddSign optimizer. It updates the weight parameter var and the momentum accumulation m in place according to the momentum accumulation m, the gradient grad, and the scalar parameters lr, alpha, sign_decay, and beta. It corresponds to the ResourceApplyAddSign API of TensorFlow.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lamb_apply_optimizer_assign/README_en.md">lamb_apply_optimizer_assign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>LAMB optimizer: completes the Adam moment update of the parameters and the update computation after bias correction.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lamb_apply_weight_assign/README_en.md">lamb_apply_weight_assign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>LAMB optimizer: completes the trust ratio weight update.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lamb_next_m_v/README_en.md">lamb_next_m_v</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>BERT LAMB optimizer graph fusion operator: completes the Adam moment update and the update computation after bias correction.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lamb_next_m_v_with_decay/README_en.md">lamb_next_m_v_with_decay</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>BERT LAMB optimizer graph fusion operator (with weight decay): completes the Adam moment update and the update computation after bias correction.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lamb_next_right/README_en.md">lamb_next_right</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>BERT LAMB optimizer graph fusion operator: computes the second moment next_v and the update denominator.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lamb_update_with_lr/README_en.md">lamb_update_with_lr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>BERT LAMB optimizer graph fusion operator: computes the trust ratio and updates parameters after clipping.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lamb_update_with_lr_v2/README_en.md">lamb_update_with_lr_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>BERT LAMB optimizer graph fusion operator (trust ratio weight update with clipping): computes the trust ratio and updates parameters after clipping.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/lars_v2_update/README_en.md">lars_v2_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>LARS-V2 optimizer gradient update: adaptively adjusts the trust coefficient of the gradient according to the L2 norm of the weight, and computes the updated gradient.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adamax/README_en.md">apply_adamax</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the single-step parameter update of the AdaMax optimizer, an Adam variant based on the infinity norm. Updates the first moment m and the infinity norm v according to the current gradient, and updates the weight parameter var, m, and v in place.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_came_part4/README_en.md">apply_came_part4</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>CAME optimizer phase 4 (parameter update phase): updates the parameter param using the confidence factors r and c according to the CAME update rule, and writes back the updated param, r, and c. sum_r and global_shape are optional inputs; when omitted, the kernel performs reduction and takes the local shape.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_ada_max/README_en.md">inplace_apply_ada_max</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the single-step parameter update of the AdaMax optimizer, an Adam variant based on the infinity norm. Updates the first moment m and the infinity norm v according to the current gradient, and updates the weight parameter var, m, and v in place. The output ports var/m/v share the same names as the inputs (GE inplace alias), and the output memory is aliased to the input memory to implement the in-place update.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_rms_prop/README_en.md">apply_rms_prop</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Executes a single-step parameter update of the RMSProp optimizer (non-centered version). It updates the squared gradient moving average ms and momentum accumulation mom according to the current gradient, and updates the weight parameter var, ms, and mom in place. It corresponds to the tf.raw_ops.ApplyRMSProp API of TensorFlow.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_rms_prop/README_en.md">inplace_apply_rms_prop</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Executes a single-step parameter update of the RMSProp optimizer. It updates the weight var, the squared gradient moving average ms, and the momentum accumulation mom through three explicit in-place outputs. This repository corresponds to the Ascend 950/GEIR implementation.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_centered_rms_prop/README_en.md">apply_centered_rms_prop</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Executes a single-step parameter update of the Centered RMSProp optimizer. In addition to the standard RMSProp, it maintains the first-order gradient moving average mg, and uses ms - mg² as the variance estimate. It updates mg, ms, and the momentum accumulation mom according to the current gradient, and updates the weight parameter var, mg, ms, and mom in place. It corresponds to the tf.raw_ops.ApplyCenteredRMSProp API of TensorFlow.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_centered_rms_prop/README_en.md">inplace_apply_centered_rms_prop</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>In-place implementation of the Centered RMSProp optimizer step. Each training step updates a set of persistent states (var/mg/ms/mom) in place. The output tensors share the GM address with the corresponding input tensors to reduce memory usage. Epsilon is added inside the sqrt (sqrt(ms - mg² + ε)). It corresponds to the ResourceApplyCenteredRMSProp API of TensorFlow.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adagrad_d/README_en.md">apply_adagrad_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>ApplyAdagrad is the core update operation of the adaptive gradient algorithm. It is mainly used to update model parameters in an optimizer such as stochastic gradient descent.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_adagrad/README_en.md">inplace_apply_adagrad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>InplaceApplyAdagrad is the single-step in-place parameter update operator of the Adagrad optimizer. It updates the parameter var and the squared gradient accumulator accum simultaneously. The outputs share the Device memory with the inputs of the same name.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_adam/README_en.md">inplace_apply_adam</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>InplaceApplyAdam updates the parameter var and the first and second moment estimates m and v in place using the Adam algorithm.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adam_w_v2/README_en.md">apply_adam_w_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the adamW optimizer functionality.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_came_part2/README_en.md">apply_came_part2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Executes part 2 of the 4-part split of the CAME optimizer (confidence-guided adaptive memory-efficient stochastic optimizer). It performs EMA updates on the gradient row/column/total statistics produced by Part 1 and the row/column second-order moments r and c of the previous step. It then computes the normalized update direction u and the sum of squares sum_square_u through confidence normalization, and updates r and c in place for Part 3 and Part 4 to consume.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/adam_apply_one/README_en.md">adam_apply_one</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the single-step computation and update of the Adam optimization algorithm for a parameter (such as a weight) in the model.</td>
  </tr>
  <tr>
    <td>math</td>
    <td><a href="../../optim/adam_apply_one_assign/README_en.md">adam_apply_one_assign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Executes a parameter update of the Adam optimizer, with 10 inputs and 3 outputs, and supports broadcast.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/adam_apply_one_with_decay/README_en.md">adam_apply_one_with_decay</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the single-step computation and update of the Adam optimization algorithm for a parameter (such as a weight) in the model, and adds weight decay on top of adam_apply_one.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/adam_apply_one_with_decay_assign/README_en.md">adam_apply_one_with_decay_assign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes the single-step computation and update of the Adam optimization algorithm for a parameter (such as a weight) in the model, and adds an assignment operation on top of adam_apply_one_with_decay to ensure that the updated value is saved correctly.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_gradient_descent/README_en.md">apply_gradient_descent</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Updates model parameters during gradient descent training.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_fused_ema_adam/README_en.md">apply_fused_ema_adam</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the FusedEmaAdam fused optimizer functionality, combining the Adam optimizer and the exponential moving average (EMA) technique.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_proximal_adagrad/README_en.md">apply_proximal_adagrad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>An optimizer that combines the Adagrad adaptive learning rate with the FOBOS (Forward-Backward Splitting) proximal algorithm. It adaptively adjusts the learning rate based on the squared gradient accumulator, and updates model parameters in place through soft thresholding (L1 regularization) and scaling (L2 regularization).</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/fused_mul_apply_keras_momentum/README_en.md">fused_mul_apply_keras_momentum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>A fused operator for the Keras-style Momentum SGD optimizer. It fuses one gradient multiplication and then updates the weight var and the momentum accumulator accum in place according to the Momentum SGD formula. It supports both standard Momentum and Nesterov Momentum modes.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/fused_sgd/README_en.md">fused_sgd</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements the FusedSgd fused optimizer functionality.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/sgd/README_en.md">sgd</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>An update operator for the stochastic gradient descent optimizer with momentum. It updates the weight parameters in place according to the SGD formula combining weight_decay, dampening, and Nesterov momentum, and simultaneously writes back the momentum accumulator accum and the first-step flag stat in place.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/fused_adamw/README_en.md">fused_adamw</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements the AdamW fused optimizer functionality with tensorlist input.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/fused_adam/README_en.md">fused_adam</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements the Adam fused optimizer functionality with tensorlist input.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/adaptive_avg_pool3d/README_en.md">adaptive_avg_pool3d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes 3D adaptive average pooling computation on the input tensor given the specified 3D output shape.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/adaptive_avg_pool2d/README_en.md">adaptive_avg_pool2d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Completes 2D adaptive average pooling computation of the input tensor with the specified 2D output shape information.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/adaptive_avg_pool3d_grad/README_en.md">adaptive_avg_pool3d_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward computation of AdaptiveAvgPool3d.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/adaptive_max_pool2d/README_en.md">adaptive_max_pool2d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core/AI CPU</td>
    <td>Computes the size of each kernel based on the input output_size, performs 2D max pooling on the input x, and outputs the pooled value y and index indices.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/adaptive_max_pool3d/README_en.md">adaptive_max_pool3d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the size of each kernel based on the input outputSize, performs 3D max pooling on the input self, and outputs the pooled value outputOut and index indicesOut. The difference between aclnnAdaptiveMaxPool3d and aclnnMaxPool3d is that only the outputSize needs to be specified, and the pooling region is divided according to the outputSize.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/adaptive_max_pool3d_grad/README_en.md">adaptive_max_pool3d_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of forward adaptive max pooling. Fills the gradient back to the coordinate of the maximum value in each adaptive window, and accumulates at the same coordinate.</td>
  </tr>
    <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool/README_en.md">avg_pool</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs 2D average pooling on the input tensor with a window of kH * kW and a stride of sH * sW, where k is kernelSize, indicating the pooling window size, and s is stride, indicating the stride of the pooling operation.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool1_d/README_en.md">avg_pool1d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs one-dimensional average pooling on the last dimension of the input tensor. Supports asymmetric padding, ceil_mode output length correction, and count_include_pad denominator selection.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool1d_avg_matrix/README_en.md">avg_pool1d_avg_matrix</a></td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI CPU</td>
    <td>Generates the average matrix weight for the 1D average pooling backward propagation scenario.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool_v2/README_en.md">avg_pool_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs two-dimensional average pooling on the input tensor with a window of kH * kW and a stride of sH * sW, where k is kernelSize (the pooling window size) and s is stride (the pooling step).</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool_v2_grad/README_en.md">avg_pool_v2_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of two-dimensional average pooling. Computes the input gradient of the forward two-dimensional average pooling.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool_grad/README_en.md">avg_pool_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of two-dimensional average pooling. Computes the input gradient of the forward two-dimensional average pooling.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool3_d/README_en.md">avg_pool3_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs three-dimensional average pooling on the input tensor with a window of kD * kH * kW and a stride of sD * sH * sW, where k is kernelSize (the pooling window size) and s is stride (the pooling step).</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool3_d_grad/README_en.md">avg_pool3_d_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of three-dimensional average pooling. Computes the input gradient of the forward three-dimensional average pooling.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/dilation2_d/README_en.md">dilation2_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a sliding-window operation independently on each channel of the input image. At each window position, the output is the maximum value of the sum of the input value and the filter value.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/global_lp_pool/README_en.md">global_lp_pool</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the Lp norm over the spatial dimensions of the input tensor: y = (sum(|x|^p))^(1/p).</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool3_d/README_en.md">max_pool3d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs 3D max pooling on the input channels of the input signal.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_v2/README_en.md">max_pool_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs max pooling on a 4D input tensor.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_ext2/README_en.md">max_pool_ext2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs max pooling on a 4D input tensor. Supports NHWC and NCHW data formats, and SAME and VALID padding modes.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_v3/README_en.md">max_pool_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs max pooling on a 3D or 4D input tensor.</td>
  </tr>
    <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_v3_grad/README_en.md">max_pool_v3_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs the backward propagation (grad) of max pooling on a 4D input tensor.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_with_argmax/README_en.md">max_pool_with_argmax</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes 2D max pooling on the input data, and simultaneously outputs the maximum value after pooling and the index of the corresponding position.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_with_argmax_v3/README_en.md">max_pool_with_argmax_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes 2D max pooling on the input data.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_grad_with_argmax/README_en.md">max_pool_grad_with_argmax</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient computation of forward max pooling MaxPoolWithArgmax.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_grad_grad_with_argmax/README_en.md">max_pool_grad_grad_with_argmax</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Second-order gradient backward propagation of max pooling. Collects values from the grad tensor to output according to the argmax index.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_grad_with_argmax_v3/README_en.md">max_pool_grad_with_argmax_v3</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient of forward max pooling MaxPoolGradWithArgmaxV3.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_grad/README_en.md">max_pool_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of forward max pooling. Backfills gradients to the coordinates of the maximum value in each window and accumulates them at the same coordinates.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool3d_grad_with_argmax/README_en.md">max_pool3d_grad_with_argmax</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of forward max pooling. Backfills gradients to the coordinates of the maximum value in each window and accumulates them at the same coordinates.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool3d_grad/README_en.md">max_pool3d_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation after forward max pooling. Backfills gradients to the coordinates of the maximum value in each window and accumulates them at the same coordinates.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool_3d_grad_grad/README_en.md">max_pool_3d_grad_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Second-order gradient of 3D max pooling. Takes values from grads according to the first matching position of orig_x and orig_y. Outputs FP16 zero when there is no match or the target is NaN.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/max_pool3d_with_argmax_v2/README_en.md">max_pool3d_with_argmax_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Provides a 3D max pooling operation for the input channels of the input signal. Outputs the pooled value out and the indices.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/avg_pool_update/README_en.md">avg_pool_update</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the update value of average pooling. Divides the summed pooling result by the number of valid elements actually covered by the pooling window to obtain the average.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/psroi_pooling_v2/README_en.md">psroi_pooling_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs position-sensitive RoI average pooling on the input feature map. Applies to object detection networks such as R-FCN.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/psroi_pooling_grad_v2_d/README_en.md">psroi_pooling_grad_v2_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Scatters the upstream gradient of PS ROI Pooling back to the input feature map space based on position-sensitive channel mapping and bin area.</td>
  </tr>
  <tr>
    <td>pooling</td>
    <td><a href="../../pooling/roi_pooling/README_en.md">roi_pooling</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs max pooling on the input feature map by ROI region. Outputs a fixed-size pooling result for tasks such as object detection.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/act_ulq_clamp_max_grad/README_en.md">act_ulq_clamp_max_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient operator for the upper-bound clamp truncation in ULQ quantization-aware training. Outputs a 0-dimensional scalar.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/act_ulq_clamp_min_grad/README_en.md">act_ulq_clamp_min_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient operator for the lower-bound clamp truncation in ULQ quantization-aware training. Outputs a 0-dimensional scalar.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/acts_ulq/README_en.md">acts_ulq</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs uniform linear quantization (ULQ) on the input data. Supports broadcast and a fixed lower bound. Outputs the quantization result, upper/lower-bound masks, and quantization loss.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/acts_ulq_input_grad/README_en.md">acts_ulq_input_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>ActsULQ backward input gradient operator for uniform linear quantization. It performs element-wise gating on the upstream gradient using the upper and lower bound masks: x_grad = y_grad * clamp_min_mask * clamp_max_mask.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/anti_hi_f4_quant/README_en.md">anti_hi_f4_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Dequantizes packed HiFloat4 tensors and outputs FLOAT16 or BFLOAT16 results.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/anti_mx_quant/README_en.md">anti_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Dequantizes the FLOAT4/FLOAT8 tensors obtained from DynamicMxQuant quantization into FLOAT16/BFLOAT16/FLOAT32 format.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/ascend_anti_quant/README_en.md">ascend_anti_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Dequantizes the input x based on the input scale and offset.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/ascend_anti_quant_v2/README_en.md">ascend_anti_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Dequantizes the input x based on the input scale and offset.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/ascend_dequant/README_en.md">ascend_dequant</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✗</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. For the contribution method, see the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/ascend_quant/README_en.md">ascend_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Quantizes the input x based on the input scale and offset. The size of scale and offset must be the last dimension of x or 1.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/ascend_quant_v2/README_en.md">ascend_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs quantization on the input x. Supports setting axis to specify the axis corresponding to scale and offset. The shape of scale and offset must be equal to the axis of x specified by axis or 1. axis currently supports setting the last two dimensions.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/ascend_requant/README_en.md">ascend_requant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Dequantization and requantization operator in the INT8 static quantization inference pipeline. It requantizes the INT32 accumulation result produced by the upstream Conv/MatMul under INT8 weights back to INT8 using the dequantization scaling factor, serving as the input for the next layer's INT8 computation.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dequant_bias/README_en.md">dequant_bias</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs dequantization on input x, converting int32 data of the input to FLOAT16/BFLOAT16 output.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dequant_situ_quant/README_en.md">dequant_situ_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Adds dequant and quant operations before and after the Situ activation function to compute DequantSituQuant of x.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dequant_swiglu_quant/README_en.md">dequant_swiglu_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Adds dequant and quant operations before and after the Swish gated linear unit activation function to compute DequantSwigluQuant of x.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dequantize/README_en.md">dequantize</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs dequantization on the quantized integer tensor, converting it back to floating-point numbers.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_block_hi_f4_quant/README_en.md">dynamic_block_hi_f4_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Dynamically block-quantizes the input tensor along the -1 and -2 axes to HiFloat4 and outputs the quantization result and scaling factors in both directions.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_block_quant/README_en.md">dynamic_block_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>For the input tensor, divides the input into multiple data blocks by the given row_block_size and col_block_size, and performs quantization at the granularity of each data block. In each block, first computes the quantization parameter scale of the current block, and quantizes the input according to scale. Outputs the final quantization result and the quantization parameter scale of each block.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_quant/README_en.md">dynamic_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs per-token symmetric dynamic quantization for the input tensor.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_dual_level_mx_quant/README_en.md">dynamic_dual_level_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Divides the input twice by the given level0BlockSize and level1BlockSize, and performs MX two-level quantization with the target data type FLOAT4 at the granularity of data blocks.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_hi_f4_quant/README_en.md">dynamic_hi_f4_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Dynamically quantizes the input tensor along the specified axis to HiFloat4 and outputs the quantization result and three-level scaling factors.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/grouped_dynamic_block_quant/README_en.md">grouped_dynamic_block_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs quantization on each group at the granularity of basic blocks according to the start value of the input grouping index, and outputs the quantization parameter scale.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/grouped_dynamic_hi_f4_quant/README_en.md">grouped_dynamic_hi_f4_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Dynamically quantizes a 2-D grouped input tensor by group_index to HiFloat4 and outputs the quantization result and three-level scaling factors.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/grouped_dynamic_mx_quant/README_en.md">grouped_dynamic_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs dynamic MX quantization with the target data type of float4/float8 on each group at the granularity of basic blocks according to the start value of the input grouping index.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/grouped_dynamic_mx_quant_with_dual_axis/README_en.md">grouped_dynamic_mx_quant_with_dual_axis</a></td>
    <td>√</td>
    <td>√</td>
    <td>√</td>
    <td>√</td>
    <td>AI Core</td>
    <td>Performs float8 dynamic MX quantization on the input data simultaneously along the last dimension and the second-to-last dimension according to the input grouping index.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_block_mx_quant/README_en.md">dynamic_block_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs MX quantization on the input variable with a data block (32*32) as the basic block, and converts it to the target data type.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/mx_to_block_mx_quant/README_en.md">mx_to_block_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Converts FP4 MX format data combined with the FP8_E8M0 scaling factor to the FP8 block quantization format, and outputs the quantization scales in the -1 axis and -2 axis directions simultaneously.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_mx_quant/README_en.md">dynamic_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs grouped float8 dynamic quantization on the input data.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_mx_quant_with_dual_axis/README_en.md">dynamic_mx_quant_with_dual_axis</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs MX quantization with the FLOAT4-class or FLOAT8-class destination data type simultaneously on the -1 and -2 axes, computing quantization scales mxscale1 and mxscale2 for every 32 values.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_quant_update_scatter/README_en.md">dynamic_quant_update_scatter</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Automatically fuses the DynamicQuantV2 and ScatterUpdate single operators into the DynamicQuantUpdateScatterV2 fused operator to implement INT4 asymmetric quantization.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_quant_update_scatter_v2/README_en.md">dynamic_quant_update_scatter_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Automatically fuses the DynamicQuantV2 and ScatterUpdate single operators into the DynamicQuantUpdateScatterV2 fused operator to implement INT4 asymmetric quantization.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/dynamic_quant_v2/README_en.md">dynamic_quant_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs per-token symmetric/asymmetric dynamic quantization for the input tensor. In the MOE use case, the smooth_scales of each expert differ and are distinguished based on the input group_index.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/fake_quant_affine_cachemask/README_en.md">fake_quant_affine_cachemask</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs fake quantization on the input data self along the specified axis using scale and zeroPoint, updates the value range of the fake-quantized output according to quantMin and quantMax, and returns the result out and the corresponding position mask.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/fake_quant_with_min_max_args/README_en.md">fake_quant_with_min_max_args</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs per-tensor fake quantization on the input x. After adjusting min/max to integer multiples of the quantization step through the Nudge algorithm, it performs quantization-dequantization operations.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/fake_quant_with_min_max_args_gradient/README_en.md">fake_quant_with_min_max_args_gradient</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The backward gradient operator of FakeQuantWithMinMaxArgs. It builds a 0/1 mask from the nudged nudgedMin/nudgedMax and applies multiplicative gating to the gradient.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/fake_quant_with_min_max_vars/README_en.md">fake_quant_with_min_max_vars</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs per-tensor fake quantization on the input x. After adjusting min/max to integer multiples of the quantization step through the Nudge algorithm, it performs quantization-dequantization operations. Unlike FakeQuantWithMinMaxArgs, min/max participate in gradient updates as trainable variables (tensor inputs), which is suitable for quantization-aware training.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/fake_quant_with_min_max_vars_gradient/README_en.md">fake_quant_with_min_max_vars_gradient</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The backward gradient operator of FakeQuantWithMinMaxVars, used for backward propagation in quantization-aware training. It builds a 0/1 mask from the nudged nudgedMin/nudgedMax, applies multiplicative gating to the gradient, and simultaneously computes the sum of out-of-range gradients of min/max.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/fake_quant_with_min_max_vars_per_channel/README_en.md">fake_quant_with_min_max_vars_per_channel</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs per-channel fake quantization on input x. Each channel along the last axis uses its own min/max to independently perform the Nudge quantization-dequantization operation. Each channel has independent quantization parameters, which better adapt to the value range differences across channels. This is suitable for quantization-aware training.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/fake_quant_with_min_max_vars_per_channel_gradient/README_en.md">fake_quant_with_min_max_vars_per_channel_gradient</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward gradient operator of FakeQuantWithMinMaxVarsPerChannel, used for backward propagation in per-channel quantization-aware training. It builds a 0/1 mask from the nudgedMin/nudgedMax after per-channel Nudge, applies multiplicative gating to the gradient, and simultaneously computes the sum of per-channel out-of-range gradients of min/max.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../matmul/flat_quant/README_en.md">flat_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>This fused operator performs two small matrix multiplications on input matrix x at once: right-multiplies by input matrix kroneckerP2 and left-multiplies by input matrix kroneckerP1, then performs per-token quantization on the matrix multiplication result.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/group_quant/README_en.md">group_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs grouping quantization on input x.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/quant_max/README_en.md">quant_max</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Quantizes input x based on the input scale, and computes amax, the maximum value of the absolute value of input x.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/grouped_quant_max/README_en.md">grouped_quant_max</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs grouping quantization on input x based on the input scale, and computes amax, the maximum value of the absolute value of input x, per group.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/quantize/README_en.md">quantize</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs quantization on input tensor x.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/swi_glu_quant/README_en.md">swi_glu_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Adds a quant operation after the SwiGlu activation function to implement SwiGluQuant computation of input x. Supports int8 or int4 quantized output.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/swiglu_mx_quant/README_en.md">swiglu_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Adds an mx_quant operation after the SwiGlu activation function to compute SwigluMxQuant of input x. Supports FP8 or FP4 quantized output.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/situ_glu_group_quant/README_en.md">situ_glu_group_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses SiTU gated activation with grouped MX quantization to implement the grouped SituGluGroupQuant computation on input x, supports FP8 quantization output, optional per-token weight scaling, and variable-length grouping via group_index.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/situ_mx_quant/README_en.md">situ_mx_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses the Situ activation function with dynamic MX quantization to compute SituMxQuant of input x. Supports FP8 quantized output.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/swiglu_mx_quant_with_dual_axis/README_en.md">swiglu_mx_quant_with_dual_axis</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Adds a group_mx_quant operation after the SwiGlu activation function to simultaneously quantize the -1 and -2 axes after the Swiglu operation of input x. Supports FP8 or FP4 quantized output.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/swiglu_hi_f4_quant/README_en.md">swiglu_hi_f4_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Fuses the SwiGLU activation function with HiFloat4 block quantization to compute SwigluHiF4Quant of input x, outputting an FP4 quantized tensor and the corresponding HIFLOAT4_SCALE scale factors.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/swiglu_backward_mx_quant_with_dual_axis/README_en.md">swiglu_backward_mx_quant_with_dual_axis</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Adds a group_mx_quant operation after the backward gradient computation function of the SwiGlu activation to simultaneously quantize the -1 and -2 axes after the Swiglu backward gradient operation of input x. Supports FP8 quantized output.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/trans_quant_param/README_en.md">trans_quant_param</a></td>
    <td>✗</td>
    <td>✗</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI CPU</td>
    <td>This operator currently has no Ascend C code implementation. Contributions from developers are welcome. See the <a href="../../CONTRIBUTING_en.md">contribution guide</a>.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/trans_quant_param_v2/README_en.md">trans_quant_param_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Converts the data type of the quantization computation parameter scale from FLOAT32 to the UINT64 type required by the hardware.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/turbo_quant/README_en.md">turbo_quant</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Normalizes the KV latent of MLA by token and quantizes it into 4bit codebook indices, and separately outputs the L2 norm scale of each token.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/ifmr/README_en.md">ifmr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Quantization method for input feature map reconstruction.</td>
  </tr>
  <tr>
    <td>quant</td>
    <td><a href="../../quant/wts_arq/README_en.md">wts_arq</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>AMCT quantization-aware training (QAT) use case.</td>
  </tr>
   <tr>
    <td>rnn</td>
    <td><a href="../../rnn/bidirection_lstm/README_en.md">bidirection_lstm</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs LSTM network computation. Receives the input sequence and initial state, and returns the output sequence and final state.</td>
  </tr>
    <tr>
    <td>rnn</td>
    <td><a href="../../rnn/bidirection_lstmv2/README_en.md">bidirection_lstmv2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Performs LSTM network computation. Receives the input sequence and initial state, and returns the output sequence and final state.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/dynamic_rnn/README_en.md">dynamic_rnn</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>A basic recurrent neural network (RNN) operator used to process sequence data. It passes temporal information through the hidden state, and is suitable for processing data with time/order dependency.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/dynamic_rnnv2/README_en.md">dynamic_rnnv2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>A basic recurrent neural network (RNN) operator used to process sequence data. It passes temporal information through the hidden state, and is suitable for processing data with time/order dependency. Supports only single-layer RNN.</td>
  </tr>
    <tr>
    <td>rnn</td>
    <td><a href="../../rnn/gru/README_en.md">gru</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements gated recurrent unit (GRU) computation. Supports multi-layer stacking, bidirectional mode, and two input modes: fixed-length sequences and variable-length sequences (PackedSequence). In training mode, outputs the intermediate gated results (r, z, n, hn, h) for backward propagation.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/gru_grad/README_en.md">gru_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of GRU. Computes the gradients of the forward input, the weight params, and the initial state hx.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/unsorted_segment_max/README_en.md">unsorted_segment_max</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The main function of unsorted_segment_max is to compute the segment-wise maximum value on a tensor.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/unsorted_segment_min/README_en.md">unsorted_segment_min</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The main function of unsorted_segment_min is to compute the segment-wise minimum on a tensor.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/unsorted_segment_sum/README_en.md">unsorted_segment_sum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The main function of unsorted_segment_sum is to compute the segment-wise sum on a tensor.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/unsorted_segment_prod/README_en.md">unsorted_segment_prod</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The main function of unsorted_segment_prod is to compute the segment-wise product on a tensor.</td>
  </tr>
  <tr>
    <td>index</td>
    <td><a href="../../index/tensor_scatter_sub/README_en.md">tensor_scatter_sub</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Copies x to the output y, then subtracts the corresponding slice in updates from y one by one at the positions specified by indices. Repeated indices are accumulated serially in input order, and the result is deterministic.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/lp_norm_reduce_v2/README_en.md">lp_norm_reduce_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Computes the reduction stage of the Lp norm (V2). The attribute p supports ±inf and any finite floating-point order; reduces |x| along axes by count, sum, power sum, max, or min, without taking the final 1/p-th root.</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/lrn/README_en.md">lrn</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>LRN (local response normalization): normalizes a 4-D NCHW input across a channel window (ACROSS_CHANNELS).</td>
  </tr>
  <tr>
    <td>norm</td>
    <td><a href="../../norm/lrn_grad/README_en.md">lrn_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>LRNGrad (LRN backward gradient): computes the backward gradient of LRN over the channel window of a 4-D NCHW input, aligned with TensorFlow LRNGrad.</td>
  </tr>
  <tr>
    <td>rnn</td>
      <td><a href="../../rnn/single_layer_lstm_grad/README_en.md">single_layer_lstm_grad</a></td>
      <td>✓</td>
      <td>✓</td>
      <td>✓</td>
      <td>✗</td>
      <td>AI Core</td>
      <td>Backward propagation of a single-layer unidirectional LSTM. Computes the gradients of the forward input x, weight w, bias b, initial hidden state initH, and initial cell state initC.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/thnn_fused_gru_cell/README_en.md">thnn_fused_gru_cell</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Executes gated fusion computation for a single time step of a GRU (Gated Recurrent Unit). Takes two gated pre-activations (input side and hidden layer side), the previous hidden state, and two optional biases as input, and produces the new hidden state hy and the intermediate storage reused for backward computation in one pass.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/thnn_fused_lstm_cell/README_en.md">thnn_fused_lstm_cell</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements the subsequent computation after matrix multiplication in the single-step forward computation of a long short-term memory (LSTM) cell.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/thnn_fused_lstm_cell_grad/README_en.md">thnn_fused_lstm_cell_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of the remaining computation after matmul in the four gates of an LSTM cell. Computes the gradients of the pre-activation values gates of the four forward output gates, the input cx, and the bias b.</td>
  </tr>
  <tr>
    <td>rnn</td>
    <td><a href="../../rnn/thnn_fused_gru_cell_grad/README_en.md">thnn_fused_gru_cell_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Backward propagation of the remaining computation after matmul in the three gates of a GRU cell. Computes the gradients of the pre-activation values gates of the three forward output gates, the forward workspace (five planes [r, z, n, hx, hn]), the input hx, and the bias b.</td>
  </tr>
  <tr>
    <td>vfusion</td>
    <td><a href="../../vfusion/modulate/README_en.md">modulate</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Implements adaptive scaling (scale) and shifting (shift) of features.</td>
  </tr>
  <tr>
    <td>vfusion</td>
    <td><a href="../../vfusion/modulate_grad/README_en.md">modulate_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of the Modulate operator. Computes the gradients of the input x, scale, and shift based on the output gradient.</td>
  </tr>
  <tr>
    <td>vfusion</td>
    <td><a href="../../vfusion/multi_scale_deformable_attention_grad/README_en.md">multi_scale_deformable_attention_grad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>The forward MultiScaleDeformableAttention operator traverses different sampling points of feature maps of different sizes through parameters such as sample location, attention weights, the mapped value features, the start index positions of multi-scale features, and the spatial sizes of multi-scale feature maps (to facilitate converting normalized sampling positions to absolute positions). The backward operator computes the gradient of the input based on the contribution of the forward input to the output and the initial gradient.</td>
  </tr>
  <tr>
    <td>vfusion</td>
    <td><a href="../../vfusion/multi_scale_deformable_attn_function/README_en.md">multi_scale_deformable_attn_function</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Traverses different sampling points of feature maps of different sizes through parameters such as sample location, attention weights, the mapped value features, the start index positions of multi-scale features, and the spatial sizes of multi-scale feature maps (to facilitate converting normalized sampling positions to absolute positions).</td>
  </tr>
  <tr>
    <td>vfusion</td>
    <td><a href="../../vfusion/normalize_bbox/README_en.md">normalize_bbox</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Converts the absolute pixel coordinates of the pre-selected boxes after filtering in the Prediction phase of object detection to relative coordinates batch by batch according to the height and width of the corresponding image. The result is not truncated. When the input box is out of bounds, the output can exceed [0, 1].</td>
  </tr>
  <tr>
    <td>vfusion</td>
    <td><a href="../../vfusion/scaled_masked_softmax_grad_v2/README_en.md">scaled_masked_softmax_grad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Backward propagation of softmax, with scaling and masking applied to the result.</td>
  </tr>
  <tr>
    <td>vfusion</td>
    <td><a href="../../vfusion/scaled_masked_softmax_v2/README_en.md">scaled_masked_softmax_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>AI Core</td>
    <td>Scales and masks the input data x, then executes the softmax output.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adam_w/README_en.md">apply_adam_w</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the AdamW optimizer functionality.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adam/README_en.md">apply_adam</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the Adam optimizer functionality.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adam_v2/README_en.md">apply_adam_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the Adam optimizer V2 functionality, supporting FP32 and FP16 data types.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_adam_d/README_en.md">apply_adam_d</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the Adam optimizer functionality.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_ftrl/README_en.md">apply_ftrl</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the FTRL optimizer functionality.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/sparse_apply_rms_prop/README_en.md">sparse_apply_rms_prop</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs an RMSProp optimizer update on the sparse rows specified by indices. Gathers the corresponding rows, applies the update formula, and scatters them back. Updates var/ms/mom in place, leaving un-hit rows unchanged. Equivalent to the TensorFlow SparseApplyRMSProp API.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/sparse_apply_proximal_adagrad/README_en.md">sparse_apply_proximal_adagrad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a ProximalAdagrad optimization on the sparse rows specified by indices, combining Adagrad adaptive learning rate with FOBOS proximal L1 soft thresholding and L2 scaling. Updates var/accum in place. Equivalent to the TensorFlow SparseApplyProximalAdagrad API.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/sparse_apply_ftrl/README_en.md">sparse_apply_ftrl</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs an FTRL-proximal optimizer update on the sparse rows specified by indices. Updates var/accum/linear in place. Equivalent to the TensorFlow SparseApplyFtrl and ResourceSparseApplyFtrl APIs.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/sparse_apply_ftrl_v2/README_en.md">sparse_apply_ftrl_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs an FTRL-proximal V2 optimizer update on the sparse rows specified by indices. Updates var/accum/linear in place. Equivalent to the TensorFlow ResourceSparseApplyFtrlV2 API.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_ftrl_v2/README_en.md">apply_ftrl_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the FTRL V2 optimizer functionality, including l2_shrinkage regularization.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_keras_momentum/README_en.md">apply_keras_momentum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Performs a single-step parameter update of the Keras Momentum optimizer. Updates the accumulator accum according to the momentum coefficient, learning rate lr, and gradient grad, and updates the weight parameter var in place in standard mode or Nesterov mode. Equivalent to the TensorFlow ResourceApplyKerasMomentum API.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_momentum/README_en.md">apply_momentum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements the momentum optimizer functionality.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_momentum/README_en.md">inplace_apply_momentum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Updates variables var and accum according to the momentum scheme. Supports both standard momentum and Nesterov momentum, and explicitly outputs var and accum.</td>
  </tr>
    <tr>
    <td>optim</td>
    <td><a href="../../optim/apply_proximal_gradient_descent/README_en.md">apply_proximal_gradient_descent</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Implements a single-step update of proximal gradient descent with L1/L2 regularization. Commonly used in optimization use cases with sparse regularization.</td>
    </tr>
    <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_proximal_gradient_descent/README_en.md">inplace_apply_proximal_gradient_descent</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Executes a single-step update of proximal gradient descent with L1/L2 regularization, and explicitly outputs the updated var_out. This repository provides a GE graph mode implementation for Ascend 950, aligned with the TensorFlow proximal gradient descent update semantics.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/sparse_apply_adadelta/README_en.md">sparse_apply_adadelta</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Sparse version of the AdaDelta optimizer operator. Updates only the parameter rows specified by indices, and updates var, accum, and accum_update in place (in-place semantics).</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/sparse_apply_adagrad/README_en.md">sparse_apply_adagrad</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Sparse version of the Adagrad optimizer operator. Selects the corresponding rows of var and accum based on indices, and updates the parameter variable and the gradient square accumulator in place with sparse gradients (in-place semantics).</td>
  </tr>
    <tr>
    <td>optim</td>
    <td><a href="../../optim/sparse_apply_adagrad_v2/README_en.md">sparse_apply_adagrad_v2</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Sparse version of the AdagradV2 optimizer operator. Updates the parameter variables and accumulators in place according to the sparse gradient and index vector.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_power_sign/README_en.md">inplace_apply_power_sign</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Executes a single-step parameter update of the PowerSign optimizer. Updates the weight `var` and the first moment `m` in place (in-place semantics).</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/inplace_apply_keras_momentum/README_en.md">inplace_apply_keras_momentum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Executes a single-step parameter update of the Keras Momentum optimizer. Updates the accumulator accum according to the momentum coefficient momentum, learning rate lr, and gradient grad, and updates the weight parameter var in place in standard mode or Nesterov mode. Aligned with the TensorFlow ResourceApplyKerasMomentum API.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/fused_mul_apply_momentum/README_en.md">fused_mul_apply_momentum</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>CANN graph-mode fusion training operator. Fuses gradient scaling (Mul) and parameter update with momentum (ApplyMomentum) into a single element-wise update. Supports standard momentum and Nesterov momentum.</td>
  </tr>
  <tr>
    <td>optim</td>
    <td><a href="../../optim/fused_mul_apply_momentum_extern/README_en.md">fused_mul_apply_momentum_extern</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>CANN graph-mode fusion training operator. Fuses gradient scaling (Mul) and parameter update with momentum (ApplyMomentum) into a single element-wise update. Computes the parameter update value according to gradient x1, scaling scalar x2, momentum, and learning rate lr. Updates the main weight var, momentum buffer accum, and low-precision weight copy var_copy in place. Supports standard momentum and Nesterov momentum.</td>
  </tr>
  <tr>
    <td>hash</td>
    <td><a href="../../hash/embedding_hash_table_apply_adam_w/README_en.md">embedding_hash_table_apply_adam_w</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Checks whether the key exists in the hash table. If it exists, updates its value. If it does not exist, inserts the key.</td>
  </tr>
  <tr>
    <td>hash</td>
    <td><a href="../../hash/embedding_hash_table_evict/README_en.md">embedding_hash_table_evict</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Searches the hash table for the bucket corresponding to the input key and marks it as evicted, resets the counter, and re-initializes the value according to the specified mode.</td>
  </tr>
  <tr>
    <td>hash</td>
    <td><a href="../../hash/embedding_hash_table_export/README_en.md">embedding_hash_table_export</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Exports the entire table.</td>
  </tr>
  <tr>
    <td>hash</td>
    <td><a href="../../hash/embedding_hash_table_import/README_en.md">embedding_hash_table_import</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Inserts the input keys and values into the hash table.</td>
  </tr>
  <tr>
    <td>hash</td>
    <td><a href="../../hash/embedding_hash_table_lookup_or_insert/README_en.md">embedding_hash_table_lookup_or_insert</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Checks whether the key exists in the table according to the key value. If it exists, does not insert the value and exports the value at the current position of the key. If it does not exist, hashes the key, finds the position, and inserts the value.</td>
  </tr>
  <tr>
    <td>hash</td>
    <td><a href="../../hash/init_embedding_hash_table/README_en.md">init_embedding_hash_table</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>✗</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Initializes the hash table.</td>
  </tr>
</tbody>
</table>
