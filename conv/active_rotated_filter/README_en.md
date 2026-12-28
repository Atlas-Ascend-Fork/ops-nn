# ActiveRotatedFilter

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

Reorders filter elements according to an index table to generate one set of filters per rotation.

Flatten the orientation, height, and width dimensions in row-major order into a dimension of length $E=AHW$. Let $o$, $i$, $p$, and $k$ denote the zero-based output channel, input channel, flattened position, and rotation index. Rotation $k$ maps position $p$ to $q(p,k)=\mathrm{indices}[p,k]-1$. The formula views the rotated tensor as a 3D tensor of shape `[O*R,I,E]`.

$$
Y[oR+k,i,q(p,k)]=X[o,i,p].
$$

## Parameter Description

In the table, `O` and `I` are the output and input channel counts, `A` is the number of orientations, `H` and `W` are the filter height and width, and `R` is the number of rotations.

| Parameter Name | Input/Output/Attribute | Description | Data Type | Data Format |
| --- | --- | --- | --- | --- |
| `x` | Input | Original filters of shape `[O,I,A,H,W]`. | FLOAT16, FLOAT, INT32 | ND |
| `indices` | Input | Table of one-based target positions of shape `[A,H,W,R]`. | INT32, INT64 | ND |
| `y` | Output | Rotated filters of shape `[O*R,I*A,H,W]` and the same type as `x`. | FLOAT16, FLOAT, INT32 | ND |

## Constraint Description

- All dimensions must be positive.
- After reshaping `indices` to `[A*H*W,R]`, each column must be a permutation of the integers from 1 through `A*H*W`.

## Invocation Description

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| Graph mode | [test_geir_active_rotated_filter](./examples/test_geir_active_rotated_filter.cpp) | Build a graph with the [ActiveRotatedFilter operator IR](./op_graph/active_rotated_filter_proto.h). |
