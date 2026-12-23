# torch_extension APIs

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-17T11:54:13.145Z pushedAt=2026-11-18T02:41:59.437Z nl=2 -->

## Instructions

To simplify operator calling, the project provides a set of APIs compatible with the native PyTorch style. This API uses the JIT mechanism (`torch.utils.cpp_extension.load`) of PyTorch to compile the C++ Kernel Wrapper in real time when it is called for the first time, bridges the PyTorch function to the aclnn API of CANN, and supports the TorchAir graph mode through GE Converter, this helps developers build models and applications.

- **Description**

  Before calling the torch\_extension APIs, ensure that the CANN Toolkit package, ops-nn package, and TorchNPU package have been installed.

- **Calling Method**

  Calling the torch\_extension APIs requires the `cann_ops_nn` module, which is defined in `${INSTALL_DIR}/python/site-packages/cann_ops_nn`, where \$\{INSTALL\_DIR\} indicates the file path after CANN installation.

  ```python
  import torch
  import torch_npu
  import cann_ops_nn
  ```

## API List

> [!NOTE]
>
> - Operator Features: Before calling an API, learn the basic knowledge of operators, including **Deterministic Algorithms**, **Batch Consistency**, and **Common Quantization Modes**. For details, see [Basic Concepts of Operators](context/basic_concept.md).
> - Symbol description: The hyphen (-) in the table indicates that the API does not support the current product.

|    API Name   |   Description     |  Determinism (A2/A3)  | Determinism (Ascend 950) | Determinism (Ascend 960) |
| ----------- | ------------------- | ------------------- | ------------------- | --- |
| [turbo_quant](../../quant/turbo_quant/docs/torchapi_turbo_quant_en.md) | Quantizes the MLA KV latent into TurboQuant 4-bit indices and a FLOAT16 scale, and returns two outputs: y and scale. Only FLOAT32 is supported for latent. | Enabled by default | - | - |
|[add_rms_norm_dynamic_quant](../../norm/add_rms_norm_dynamic_mx_quant/docs/torchapi_add_rms_norm_dynamic_quant_en.md)|Fuses Add, RmsNorm, and MX dynamic quantization. Performs dynamic MX quantization along the trailing axis in groups of blocksize=32 and supports three-way residual addition. Outputs FP4/FP8 quantization results, the addition result, quantization scales, and the reciprocal of the standard deviation.|-|Enabled by default| Enabled by default |
|[situ_glu](../../activation/situ_glu/docs/torchapi_situ_glu_en.md)|Activation function of the SiTU gated linear unit. The input tensor is divided into two halves: gated and upper path along the specified dimension, and the output is calculated based on the SiTU formula.|Enabled by default|Enabled by default| Enabled by default |
|[situ_glu_grad](../../activation/situ_glu_grad/docs/torchapi_situ_glu_grad_en.md)|Backward gradient computation of the activation function of the SiTU gated linear unit. The input gradient is calculated based on the upstream gradient and forward input.|Enabled by default|Enabled by default| Enabled by default |
|[situ_glu_group](../../activation/situ_glu_group/docs/torchapi_situ_glu_group_en.md)|SiTU gated linear unit activation function. The input tensor is split into two halves (gated and upper path) along the specified dimension, and the output is computed based on the SiTU formula. The optional per-row weight and group index are supported.|-|Enabled by default|Enabled by default|
|[situ_glu_group_grad](../../activation/situ_glu_group_grad/docs/torchapi_situ_glu_group_grad_en.md)|Backward gradient computation of the SiTU gated linear unit activation function (with grouping and routing weights). The optional weight/group_index inputs and the required grad_weight output are supported.|-|Enabled by default|Enabled by default|
|[swiglu_group](../../activation/swiglu_group/docs/torchapi_swiglu_group_en.md)|SwiGLU grouped activation operator. Splits the input tensor into two parts along the last dimension, performs clamp and sigmoid operations on each part, and multiplies the results. Optional weights and group indices are supported.|-|Enabled by default| Enabled by default |
|[cla_gate_quant](../../activation/cla_gate_quant/docs/torchapi_cla_gate_quant_en.md)|Integrates the CLA 2-channel head-wise gate weighting and MX dynamic block quantization, and supports FP8/FP4 single-axis or dual-axis quantization output.|-|Enabled by default| Enabled by default |
|[cla_gate_backward](../../activation/cla_gate_backward/docs/torchapi_cla_gate_backward_en.md)|Backward operator corresponding to cla_gate_quant. Does not perform gradient quantization.|-|Enabled by default| Enabled by default |
|[clipped_swiglu](../../activation/clipped_swiglu/docs/torchapi_clipped_swiglu_en.md)|Performs a clipped Swish Gated Linear Unit (SwiGlu) activation function, and implements the SwiGlu computation of x.|Enabled by default|Enabled by default| Enabled by default |
|[clipped_swiglu_grad](../../activation/clipped_swiglu_grad/docs/torchapi_clipped_swiglu_grad_en.md)|Backward gradient operator of ClippedSwiglu. Recomputes the clamp mask and sigmoid based on the upstream gradient grad_y and forward input x, and outputs grad_x.|-|Enabled by default| Enabled by default |
|[swiglu_group_backward](../../activation/swiglu_group_grad/docs/torchapi_swiglu_group_backward_en.md)|Backward gradient operator of the ClampedSwiglu activation function. Recomputes the clamp mask and sigmoid from the upstream gradient grad_output and forward input x, and outputs grad_x and the optional grad_weight.|-|Enabled by default| Enabled by default |
|[swiglu_group_quant](../../activation/swiglu_group_quant/docs/torchapi_swiglu_group_quant_en.md)|Fuses SwiGLU grouped activation with quantization. Supports output in multiple quantization modes such as FP8 based on the SwiGLU computation.|-|Enabled by default| Enabled by default |
|[swiglu_group_quant_with_dual_axis](../../activation/swiglu_group_quant_with_dual_axis/docs/torchapi_swiglu_group_quant_with_dual_axis_en.md)|Fuses ClippedSwiGLU with MX quantization in two directions, and supports optional grouping, weight, and activation original value output.|-|Enabled by default| Enabled by default |
|[rms_norm_dynamic_quant](../../norm/rms_norm_dynamic_quant/docs/torchapi_rms_norm_dynamic_quant_en.md)|Fuses RMS Normalization with INT8 dynamic quantization and outputs the quantized tensor and scaling factors.|Enabled by default|-| - |
|[swiglu_backward_group_quant_with_dual_axis](../../activation/swiglu_backward_group_quant_with_dual_axis/docs/torchapi_swiglu_backward_group_quant_with_dual_axis_en.md)|Fuses the SwiGLU backward computation with Clamp and weight and dual-axis dynamic MX quantization. Supports the group use case and FP8 E4M3FN/E5M2 output.|-|Enabled by default| Enabled by default |
|[grouped_dynamic_mx_quant_with_dual_axis](../../quant/grouped_dynamic_mx_quant_with_dual_axis/docs/torchapi_grouped_dynamic_mx_quant_with_dual_axis_en.md)|Performs dynamic MX quantization on the 2D input `x` along both the last and second-to-last dimensions based on the row grouping described by `group_index`, and outputs FP8 quantization results in both directions and the corresponding FLOAT8_E8M0 scaling factors.|-|Enabled by default| Enabled by default |
|[quant_matmul_activation_quant](../../matmul/quant_matmul_activation_quant/docs/torchapi_quant_matmul_activation_quant_en.md)| Fuses quantized matrix multiplication, GELU/SwiGLU/SiLU activation, and dynamic MX quantization. The weight supports ND and NZ formats. |-|Enabled by default| - |
|[flat_quant](../../matmul/flat_quant/docs/torchapi_flat_quant_en.md)| Performs two Kronecker product-based small matmuls on matrix x in sequence, and then quantizes the matmul results. |Enabled by default|Enabled by default| Enabled by default |
|[rotate_quant](../../matmul/rotate_quant/docs/torchapi_rotate_quant_en.md)| Performs rotation matrix multiplication and quantization on the input in segments along the last dimension. Ascend 950 supports selecting different rotation matrices by grouping along the M axis. |Enabled by default|Enabled by default| Enabled by default |
|[matmul_emu_split_weight](../../matmul/matmul_emu_split_weight/docs/torchapi_matmul_emu_split_weight_en.md)| The dual-channel BF16 GEMM fusion is used to simulate the FP32 precision matrix multiplication. The FP32 weight is split into high-order BF16 and low-order residual BF16 in offline mode. In the inference phase, BF16 GEMM is executed twice and linear combination is performed. The activation value remains BF16 throughout the entire process. The two matrix multiplications run on the Cube. |Enabled by default|Enabled by default| Enabled by default |
|[chunk_loss](../../loss/chunk_loss/docs/torchapi_chunk_loss_en.md)| Fuses the language model projection and cross-entropy loss for one chunk. | Enabled by default | Enabled by default | - |
|[cross_entropy_sum_exp_and_index_logit](../../loss/cross_entropy_sum_exp_and_index_logit/docs/torchapi_cross_entropy_sum_exp_and_index_logit_en.md)| CrossEntropy local computing fusion operator for the Vocab parallel (Tensor Parallel) scenario.|-| Enabled by default | Enabled by default |
|[inplace_cross_entropy_sum_exp_and_index_logit](../../loss/inplace_cross_entropy_sum_exp_and_index_logit/docs/torchapi_inplace_cross_entropy_sum_exp_and_index_logit_en.md)| Fused operator for CrossEntropy local computation in vocab parallel (Tensor Parallel) use cases (in-place update version).|-| Enabled by default | - |
|[mx_to_block_mx_quant](../../quant/mx_to_block_mx_quant/docs/torchapi_mx_to_block_mx_quant_en.md)| Converts the FLOAT4 tensor obtained by calling npu_dynamic_mx_quant together with the FLOAT8_E8M0 scaling coefficients into the FLOAT8 block quantization format, and outputs quantization scales along both the -1 axis and -2 axis.|-| Enabled by default | Enabled by default |
|[dynamic_block_quant](../../quant/dynamic_block_mx_quant/docs/torchapi_dynamic_block_mx_quant_en.md)|Performs MX quantization with 32×32 data blocks, and outputs FP4/FP8 quantization results with -1/-2 axis FLOAT8_E8M0 scales. Supports scale_alg=0/1/2, FP16/BF16/FP32 input, and optional max_low_bound.|-|Enabled by default|Enabled by default|
|[dequant_situ_quant](../../quant/dequant_situ_quant/docs/torchapi_dequant_situ_quant_en.md)|Add the dequant and quant operations before and after the Situ activation function to implement the DequantSituQuant computation of x.|Enabled by default|-| - |
|[situ_mx_quant](../../quant/situ_mx_quant/docs/torchapi_situ_mx_quant_en.md)|Fuses the Situ activation function with dynamic MX quantization to implement the SituMxQuant computation of x. Supports FP8 quantized output.|-|Enabled by default| Enabled by default |
|[fused_matmul](../../matmul/fused_mat_mul/docs/torchapi_fused_matmul_en.md)|Fuses matrix multiplication and general vector computation.|-|Enabled by default| Enabled by default |
|[confidence_head_fused](../../matmul/confidence_head_fused/docs/torchapi_confidence_head_fused_en.md)|Logically concatenates hidden and optional markov_emb, then performs matrix-vector multiplication. Fuses row-wise bias, temperature scaling, optional clipping, and Sigmoid. Outputs FP32 confidence.|-|Enabled by default| Enabled by default |
|[transpose_quant_batch_mat_mul](../../matmul/transpose_quant_batch_mat_mul/docs/torchapi_transpose_quant_batch_mat_mul_en.md)|Performs quantized matrix multiplication of tensors x1 and x2. Supports three quantization modes: MX (MXFP8/MXFP4), FP8 (K-C, FLOAT8_E5M2/E4M3FN+float32 scale), and HIFP8 (HIFLOAT8+uint64 scale). Outputs FLOAT16/BFLOAT16 results.|-|Enabled by default| Enabled by default |
|[transpose_batch_mat_mul](../../matmul/transpose_batch_mat_mul/docs/torchapi_transpose_batch_mat_mul_en.md)|Performs matrix multiplication of 3D tensors x1 and x2. Supports perm transposition, batch_split_factor splitting, and INT8 quantization output with FLOAT16+scale.|Enabled by default|Enabled by default| Enabled by default |
|[gemm_syrk](../../matmul/gemm_syrk/docs/torchapi_gemm_syrk_en.md)|Symmetric rank-k update. Computes the product of α, A, and the transpose of A, adds it to the product of β and input C, and updates the symmetric matrix C in place.|-|Enabled by default| - |
|[gemm_symm](../../matmul/gemm_symm/docs/torchapi_gemm_symm_en.md)|Symmetric matrix multiplication. Default is_inplace=True computes α×(sym(A)@B) + β×C (side supports only "left") and updates C in place; is_inplace=False computes Y = α×(A@B) + β×C into a new tensor.|-|Enabled by default|Enabled by default|
|[quant_max](../../quant/quant_max_v2/docs/torchapi_quant_max_en.md)|Computes the maximum absolute value amax of the input by group (optional) and outputs the quantization result y. Both static (scale given) and dynamic (coefficient computed from amax, with y_scale output) quantization modes are supported.|-|Enabled by default|-|
