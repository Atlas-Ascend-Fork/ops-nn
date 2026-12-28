# ActiveRotatedFilterGrad

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| :--- | :---: |
| <term>Ascend 960PR&960DT products</term> | × |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function Description

Uses the forward rotation indices to sum the gradients from all rotations at each original filter position.

Flatten the orientation, height, and width dimensions in row-major order into a dimension of length $E=AHW$. Let $o$, $i$, $p$, and $k$ denote the zero-based output channel, input channel, flattened position, and rotation index. Rotation $k$ maps position $p$ to $q(p,k)=\mathrm{indices}[p,k]-1$. The formula views the gradient of the rotated filters as a 3D tensor of shape `[O*R,I,E]`.

$$
X_{\mathrm{grad}}[o,i,p]=\sum_{k=0}^{R-1}Y_{\mathrm{grad}}[oR+k,i,q(p,k)].
$$

## Parameter Description

In the table, `O` and `I` are the output and input channel counts, `A` is the number of orientations, `H` and `W` are the filter height and width, and `R` is the number of rotations.

| Parameter Name | Input/Output/Attribute | Description | Data Type | Data Format |
| --- | --- | --- | --- | --- |
| `y_grad` | Input | Gradient of the rotated filters, of shape `[O*R,I*A,H,W]`. | FLOAT16, FLOAT, INT32 | ND |
| `indices` | Input | Table of one-based target positions of shape `[A,H,W,R]`. | INT32, INT64 | ND |
| `x_grad` | Output | Gradient of the original filters, of shape `[O,I,A,H,W]` and the same type as `y_grad`. | FLOAT16, FLOAT, INT32 | ND |

## Constraint Description

- All dimensions must be positive.
- After reshaping `indices` to `[A*H*W,R]`, each column must be a permutation of the integers from 1 through `A*H*W`.
- For INT32 input, the gradient sum at each position must fit in INT32.

## Invocation Description

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| Graph mode | [test_geir_active_rotated_filter_grad](./examples/test_geir_active_rotated_filter_grad.cpp) | Build a graph with the [ActiveRotatedFilterGrad operator IR](./op_graph/active_rotated_filter_grad_proto.h). |
