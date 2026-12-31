# QuantBatchMatmulInplaceAddTransposeFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:16:56.236Z pushedAt=2026-11-25T07:56:35.476Z nl=2 -->

## Fusion Pattern

This fusion rule fuses the `Transpose` or `TransposeD` before the `x1` input of `QuantBatchMatmulInplaceAdd` with the target operator, and negates `transpose_x1`. When the condition is satisfied, it simultaneously fuses the transpose or equivalent `Reshape` before `x1_scale`; the intermediate `Bitcast` is preserved. `x2`, `x2_scale`, and `transpose_x2` remain unchanged.

Diagram conventions:

- The inputs are `x1`, `x2`, `x1_scale`, `x2_scale`, and `yRef`; `yRef` is the accumulation input, corresponding to the operator input `y`, and the output `y` keeps the in-place accumulation relationship.
- `t1` and `t2` represent `transpose_x1` and `transpose_x2` before fusion, respectively, and `!t1` represents logical negation. This rule fuses only when `t1=false` and `t2=false`; after fusion, `transpose_x1=true` and `transpose_x2=false`.
- `M` and `N` are the number of rows and columns of the result matrix, respectively, and `K` is the reduction dimension of the matrix multiplication. Shapes are represented with square brackets; "singleton dimension" means a dimension whose length is 1.
- The diagram omits the transpose dimension order and the input of the Reshape target shape. The diagram expresses the conversion relationship; the actual input and fusion result must conform to the operator specification.

### Fusing Only the Transpose of x1

Fuse the `Transpose` or `TransposeD` before `x1` into the target operator, and negate `transpose_x1`. If a transpose satisfying the condition also exists before `x1_scale`, fuse it simultaneously. `x2` and `x2_scale` keep their original connections.

![Fuse only x1 side transpose](../../../docs/en/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_1.png)

### No Fusion When Only x2 Is Transposed

When a conversion node exists only before `x2` or `x2_scale`, this rule is not triggered, and the graph structure remains unchanged.

![Do not fuse when transpose exists only on x2 side](../../../docs/en/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_2.png)

### Fusing Only the Transpose of x1 When Both Inputs Are Transposed

When transpose exists before both data paths, fuse only the `x1` and the `x1_scale` conversion that satisfies the condition. The `Transpose`, `TransposeD`, `Reshape`, `Bitcast` before `x2` and `x2_scale`, and their connections remain unchanged.

![Fuse only x1 side when transpose exists on both sides](../../../docs/en/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_3.png)

### Reshape Fusion for x1_scale in MX Quantization

Under static shape, for a three-dimensional `x1_scale` whose data type is `FLOAT8_E8M0`, when the first two dimensions of its `Reshape` input and output are swapped, and at least one of these two dimensions has length 1, it can be regarded as an equivalent transpose. For example, the shape changes from `[1, M, 2]` to `[M, 1, 2]`. When fusing the `x1` transpose, this `Reshape` can be fused simultaneously; the `Reshape` before `x2_scale` is preserved.

![Reshape fusion of x1_scale in MX quantization](../../../docs/en/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_4.png)

### Transpose Fusion That Preserves Bitcast

For the structure "transpose node → `Bitcast` → target operator", fuse the transpose and preserve the `Bitcast`. `x1` and `x1_scale` can each contain one `Bitcast`; the two paths are not required to contain one simultaneously. The `x2` and `x2_scale` branches remain unchanged. For the shared node restriction of this pattern, see [Usage Constraints](#constraints).

![Transpose fusion preserving Bitcast](../../../docs/en/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_5.png)

### Reshape Fusion for x1_scale That Preserves Bitcast

The `x1_scale` branch can be "`Reshape` → `Bitcast` → target operator". When the `Reshape` satisfies the equivalent transpose condition, and the pattern with `Bitcast` is identified, fuse this `Reshape` and preserve the `Bitcast`. The diagram shows the static MX quantization use case; for the restriction of the dynamic shape combination, see [Usage Constraints](#constraints).

![x1_scale Reshape fusion preserving Bitcast](../../../docs/en/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_6.png)

### Preserving the Connection for a Single-Element Scale

Taking HIFLOAT8 per-tensor quantization as an example, `x1_scale` and `x2_scale` are both one-dimensional tensors with data type FLOAT32 and shape `[1]`, each containing one quantization coefficient. When no conversion node exists before the two scale paths, keep the original connection and fuse only the `x1` side transpose. Here `[1]` is not the shape `[]` of a zero-dimensional tensor.

![Single-element scale keeps original connection](../../../docs/en/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_7.png)

### Reshape Fusion for x1_scale with Dynamic Shapes

When the data input shape contains unknown dimensions, the `Reshape` before `x1_scale` can be identified, and the singleton dimension condition of static shape is not required. The input graph must ensure that this `Reshape` is equivalent to the required transpose. The diagram does not contain `Bitcast`; this describes the fusion pattern and does not mean that the operator supports arbitrary unknown-dimension input.

![Reshape fusion of x1_scale under dynamic shape](../../../docs/en/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_8.png)

### Other Reshape Operations with a Singleton Dimension

Under static shape, if the `x1_scale` input has at least two dimensions, and at least one of the last two dimensions has length 1, the `Reshape` before it can also be identified, for example, the shape changes from `[8, 1]` to `[1, 8]`. The input graph must ensure that the `Reshape` is equivalent to the transpose, and the actual quantization pattern and parameter combination must still conform to the operator specification.

![Other Reshape satisfying singleton dimension condition](../../../docs/en/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_9.png)

### No Conversion Node Before x1_scale

When `x1_scale` directly connects to the target operator and no identifiable conversion exists before it, or when the optional input `x1_scale` is not connected, this branch remains unchanged and does not prevent the `x1` transpose fusion. `x2_scale` must keep a valid input connection.

![x1_scale has no conversion node](../../../docs/en/figures/QuantBatchMatmulInplaceAddTransposeFusionPass_10.png)

## Constraints

- Before fusion, `transpose_x1=false` and `transpose_x2=false` must be satisfied, to ensure that the transpose attributes after fusion satisfy the backend requirement; other attribute combinations keep the original graph.
- An identifiable `Transpose` or `TransposeD` must exist before `x1`, directly connecting to the target operator or connecting through one `Bitcast`. Only `Reshape` or only the `x2` side transpose cannot trigger this rule.
- The data transpose must be consistent with the matrix multiplication transpose semantics, and the scale conversion must keep the correspondence between the quantization coefficient and the data; arbitrary dimension permutation or arbitrary Reshape cannot be regarded as an equivalent transpose.
- The pattern containing `Bitcast` is used only for graphs where the conversion node to be fused is not shared by other computation branches; the numerical correctness of a shared branch is not within the guarantee range of this pattern.
- The fusion pattern with `Bitcast` must pass the capability check of the target platform; platforms that do not support this pattern keep the original graph. This restriction does not affect the pattern without `Bitcast`.
- Each target node independently identifies the dynamic shape based on its own `x1` and `x2` shapes, and is not affected by previously processed nodes or the graph. The "`Reshape` → `Bitcast`" combination of dynamic shape must still satisfy the platform capability and other fusion conditions. Here dynamic shape means containing unknown dimensions, which is not the same concept as MX dynamic quantization.
- The actual data type, quantization pattern, shape, and transpose attributes must conform to [QuantBatchMatmulInplaceAdd operator description](../README_en.md). This operator currently requires `transpose_x1=true` and `transpose_x2=false`; the attribute negation in the diagram does not extend the supported range of the operator.

## Applicable Products

<!-- npu="960" id2 -->
- <term>Ascend 960DT products</term>
<!-- end id2 -->
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>
<!-- end id1 -->
