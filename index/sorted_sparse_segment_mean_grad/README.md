# SortedSparseSegmentMeanGrad

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                          |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                          |    √     |
| <term>Atlas A3系列产品</term>    |    ×     |
| <term>Atlas A2系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：计算SparseSegmentMean的反向梯度，计算结果与SparseSegmentMeanGrad相同。区别在于本算子要求输入的indices已经按升序排序，并由pre_location_indices记录排序前的位置，算子内部不再排序。
- 计算公式：

  记x的首维长度为M（分段数），sorted_indices、pre_location_indices和segment_ids的元素个数均为N，输出y的首维长度为output_dim0，pre_location_indices的第p个元素为$t_p$。先统计每个分段被引用的次数：

  $$
  c_s = \sum_{j=0}^{N-1} [\, \mathrm{segment\_ids}_j = s \,], \quad s = 0, 1, \ldots, M-1
  $$

  再按引用次数取平均并散射回输出：

  $$
  y_{i} = \sum_{p=0}^{N-1} [\, \mathrm{sorted\_indices}_p = i \,] \cdot \frac{x_{\mathrm{segment\_ids}_{t_p}}}{\max(c_{\mathrm{segment\_ids}_{t_p}},\ 1)}, \quad i = 0, 1, \ldots, \mathrm{output\_dim0}-1
  $$

  其中$x_s$和$y_i$分别表示x的第s行和y的第i行，$[\,\cdot\,]$为条件成立时取1、否则取0。未被任何sorted_indices引用的输出行取值为0。

- 示例：

  输入x为[[1, 2], [3, 4]]，sorted_indices为[0, 2, 2]，pre_location_indices为[1, 0, 2]，segment_ids为[0, 1, 1]，output_dim0为[3]时，算子的计算结果为：

  &emsp;&emsp;[[1.5, 2],

  &emsp;&emsp;&nbsp;[0, 0],

  &emsp;&emsp;&nbsp;[2.5, 4]]

  其中，正向SparseSegmentMean的indices为[2, 0, 2]，按升序排序后得到sorted_indices，pre_location_indices记录排序后每个元素在排序前的位置。分段0被引用1次，分段1被引用2次，因此y的第0行等于x[1]除以2，y的第2行等于x[0]加上x[1]除以2。y的第1行没有被引用，取值为0。

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
    <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出/属性</th>
        <th>描述</th>
        <th>数据类型</th>
        <th>数据格式</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>x</td>
        <td>输入</td>
        <td>正向SparseSegmentMean传播回来的梯度，对应计算公式中的x。首维长度为分段数M。</td>
        <td>FLOAT、FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>sorted_indices</td>
        <td>输入</td>
        <td>正向SparseSegmentMean的indices按升序排序后的结果，对应计算公式中的sorted_indices，指定每个梯度散射到y的哪一行。1维Tensor，取值范围为[0, output_dim0)。</td>
        <td>INT64、INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>pre_location_indices</td>
        <td>输入</td>
        <td>sorted_indices中每个元素在排序前的位置，对应计算公式中的pre_location_indices的第p个元素。1维Tensor，元素个数与sorted_indices相同。</td>
        <td>INT64、INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>segment_ids</td>
        <td>输入</td>
        <td>正向SparseSegmentMean使用的分段编号，对应计算公式中的segment_ids。1维Tensor，元素个数与sorted_indices相同。</td>
        <td>INT64、INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>output_dim0</td>
        <td>输入</td>
        <td>输出y的首维长度，对应计算公式中的output_dim0。shape为[1]的Tensor。</td>
        <td>INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>y</td>
        <td>输出</td>
        <td>散射后的梯度，对应计算公式中的y。shape为output_dim0拼接x除首维外的各维。</td>
        <td>FLOAT、FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
    </tbody></table>

## 约束说明

- x的维度数量必须大于等于1，且不能为空Tensor。
- y的数据类型必须与x一致；y的维度数量必须与x相同，且除首维外的各维大小必须与x一致。
- sorted_indices、pre_location_indices和segment_ids必须是元素个数大于0的1维Tensor，且三者的元素个数必须相同。
- output_dim0必须是shape为[1]、数据类型为INT32的Tensor。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| 图模式调用 | [test_geir_sorted_sparse_segment_mean_grad](./examples/test_geir_sorted_sparse_segment_mean_grad.cpp) | 通过[算子IR](./op_graph/sorted_sparse_segment_mean_grad_proto.h)构图方式调用SortedSparseSegmentMeanGrad算子。 |
