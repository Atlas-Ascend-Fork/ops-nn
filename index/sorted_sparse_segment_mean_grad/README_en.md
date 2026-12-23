# SortedSparseSegmentMeanGrad

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                          |    √     |
| <term>Ascend 950PR&950DT products</term>                          |    √     |
| <term>Atlas A3 products</term>    |    ×     |
| <term>Atlas A2 products</term>     |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Function

- Operator function: Computes the backward gradient of SparseSegmentMean. The computation result is the same as that of SparseSegmentMeanGrad. The difference is that this operator requires that the input indices have been sorted in ascending order and that pre_location_indices records the positions before sorting, so the operator does not sort internally.
- Formula:

  Let the length of the first dimension of x be $M$ (number of segments), the numbers of elements of sorted_indices, pre_location_indices, and segment_ids be $N$, the length of the first dimension of the output y be `output_dim0`, and the p-th element of pre_location_indices be $t_p$. First, count the number of times each segment is referenced:

  $$
  c_s = \sum_{j=0}^{N-1} [\, \mathrm{segment\_ids}_j = s \,], \quad s = 0, 1, \ldots, M-1
  $$

  Then compute the average by the reference count and scatter it back to the output:

  $$
  y_{i} = \sum_{p=0}^{N-1} [\, \mathrm{sorted\_indices}_p = i \,] \cdot \frac{x_{\mathrm{segment\_ids}_{t_p}}}{\max(c_{\mathrm{segment\_ids}_{t_p}},\ 1)}, \quad i = 0, 1, \ldots, \mathrm{output\_dim0}-1
  $$

  Here, $x_s$ and $y_i$ denote the $s$-th row of x and the $i$-th row of y respectively. $[\,\cdot\,]$ takes 1 when the condition holds and 0 otherwise. Output rows not referenced by any sorted_indices have the value 0.

- Example:

  When the input x is [[1, 2], [3, 4]], sorted_indices is [0, 2, 2], pre_location_indices is [1, 0, 2], segment_ids is [0, 1, 1], and output_dim0 is [3], the computation result of the operator is:

  &emsp;&emsp;[[1.5, 2],

  &emsp;&emsp;&nbsp;[0, 0],

  &emsp;&emsp;&nbsp;[2.5, 4]]

  Here, the indices of forward SparseSegmentMean are [2, 0, 2]. sorted_indices is obtained by sorting them in ascending order, and pre_location_indices records the position of each element before sorting. Segment 0 is referenced once, and segment 1 is referenced twice. Therefore, row 0 of y equals x[1] divided by 2, and row 2 of y equals x[0] plus x[1] divided by 2. Row 1 of y is not referenced, so its value is 0.

## Parameters

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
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
        <td>x</td>
        <td>Input</td>
        <td>Gradient propagated back from forward SparseSegmentMean, corresponding to x in the formula. The length of the first dimension is the number of segments M.</td>
        <td>FLOAT, FLOAT16, BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>sorted_indices</td>
        <td>Input</td>
        <td>Result of sorting the indices of forward SparseSegmentMean in ascending order, corresponding to sorted_indices in the formula. It specifies the row of y to which each gradient is scattered. 1-dimensional tensor, with the value range [0, output_dim0).</td>
        <td>INT64, INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>pre_location_indices</td>
        <td>Input</td>
        <td>Position of each element of sorted_indices before sorting, corresponding to the p-th element of pre_location_indices in the formula. 1-dimensional tensor, with the same number of elements as sorted_indices.</td>
        <td>INT64, INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>segment_ids</td>
        <td>Input</td>
        <td>Segment numbers used by forward SparseSegmentMean, corresponding to segment_ids in the formula. 1-dimensional tensor, with the same number of elements as sorted_indices.</td>
        <td>INT64, INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>output_dim0</td>
        <td>Input</td>
        <td>Length of the first dimension of the output y, corresponding to output_dim0 in the formula. Tensor with the shape [1].</td>
        <td>INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>y</td>
        <td>Output</td>
        <td>Scattered gradient, corresponding to y in the formula. The shape is output_dim0 concatenated with the dimensions of x except the first dimension.</td>
        <td>FLOAT, FLOAT16, BFLOAT16</td>
        <td>ND</td>
      </tr>
    </tbody></table>

## Constraints

- The number of dimensions of x must be greater than or equal to 1, and x cannot be an empty tensor.
- The data type of y must be the same as that of x. The number of dimensions of y must be the same as that of x, and the size of each dimension except the first dimension must be the same as that of x.
- sorted_indices, pre_location_indices, and segment_ids must be 1-dimensional tensors with more than 0 elements, and the numbers of their elements must be the same.
- output_dim0 must be a tensor with the shape [1] and the data type INT32.

## Invocation Description

| Invocation method | Invocation sample | Description |
| :--- | :--- | :--- |
| Graph-mode invocation | [test_geir_sorted_sparse_segment_mean_grad](./examples/test_geir_sorted_sparse_segment_mean_grad.cpp) | Calls the SortedSparseSegmentMeanGrad operator by building a graph through the [operator IR](./op_graph/sorted_sparse_segment_mean_grad_proto.h). |
