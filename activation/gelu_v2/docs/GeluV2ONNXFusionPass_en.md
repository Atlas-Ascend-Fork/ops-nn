# GeluV2ONNXFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:39:26.792Z pushedAt=2026-11-25T07:56:35.145Z nl=2 -->

## Fusion Pattern

This fusion combines small operators into a single GeluV2 operator. The erf scenario supports three topologies (RealDiv with the 0.5 constant in two positions, and TrueDiv), each expanded into eight variants by Add/Mul input order for a total of 24 patterns. The tanh scenario matches the full approximation formula of the kernel computation, expanded into 32 variants by κ/β/1.0 constant position × outer multiplication order (the 0.5 constant matches only the multiply-first form), for a total of 56 patterns.

Formula:

- erf scenario (approximate="none"):

  $$
  gelu(x) = 0.5 \times x \times (1 + erf(x \div \sqrt{2}))
  $$

- tanh scenario (approximate="tanh", full approximation consistent with the kernel):

  $$
  gelu(x) = 0.5 \times x \times (1 + tanh(\sqrt{2 \div \pi} \times (x + 0.044715 \times x^3)))
  $$

### erf scenario (approximate="none")

Scenario 1: The div node is RealDiv (division form), and the 0.5 constant is multiplied with x first:

![](../../../docs/en/figures/gelu_v2_onnx_fusion_pass_erf_1.png)

Scenario 2: The div node is RealDiv (division form), and the 0.5 constant is at the last Mul:

![](../../../docs/en/figures/gelu_v2_onnx_fusion_pass_erf_2.png)

Scenario 3: The div node is Mul (equivalent division TrueDiv), and the 0.5 constant is multiplied with x first:

![](../../../docs/en/figures/gelu_v2_onnx_fusion_pass_erf_3.png)

### tanh scenario (approximate="tanh")

Scenario 4: Full approximation formula. The inner chain is `Mul(x,x) → Mul(·,x) → Mul(·,κ) → Add(x,·) → Mul(β,·) → Tanh`, and the outer 0.5 multiplication chain is the same as in the erf scenario (the 0.5 constant position is fixed as multiply-first, and the input order is enumerated across 32 variants). The following figure shows the PyTorch export canonical form (κ/β/1.0 constants at the first input, 0.5 at mul0), with constants annotated on the connection lines:

![](../../../docs/en/figures/gelu_v2_onnx_fusion_pass_tanh.png)

## Constraints

- Data type constraints:
  - The input x supports FLOAT16, FLOAT32, and BFLOAT16.
  - The formula constants (the erf div constant, the tanh κ/β constants, 1.0, and 0.5) must be FLOAT16 or FLOAT32 scalars.

- Constant value constraints:
  - The erf div constant is matched by scenario (FLOAT32 tolerance 0.00001, FLOAT16 tolerance 0.001):

    | Scenario | RealDiv (division form) | TrueDiv (Mul form) |
    | ---- | ---- | ---- |
    | erf (approximate="none") | 1.41421356 (√2) | 0.70710678 (1/√2) |

  - tanh inner constants: β = 0.79788456 (√(2/π), same tolerance as above), κ = 0.044715 (tolerance 0.0001).

  - The Add constant must equal 1.0, and the Mul constant must equal 0.5.
  - Constant values must not be NaN (NaN compares false against any tolerance, and is explicitly rejected during parsing).

- Topology constraints:
  - The output of an intermediate node can only be consumed by the next node in the subgraph. If any intermediate result is reused by a node outside the subgraph, fusion is skipped (the tanh scenario has eight intermediate nodes: squareMul/cubeMul/kappaMul/innerAdd/betaMul/Tanh/add/mul0).
  - The erf div node requires x at the first input and the constant at the second input. In the TrueDiv (Mul form) scenario, x must not be a scalar.
  - The tanh inner chain is fixed: `squareMul=Mul(x,x)`, `cubeMul=Mul(squareMul,x)` (left-associative), and the inner Add (innerAdd) is `Add(x, κx³)` (read order). The 0.5 constant is fixed as multiply-first (mul0 family). The κ/β/1.0 constant positions and the outer multiplication order are not limited.
  - The constant input position of the erf Add/Mul nodes is not limited (two export orders are supported).

- Dynamic shape scenarios are supported, and the output shape is consistent with the input x.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->
