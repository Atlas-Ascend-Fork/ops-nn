# ScatterSub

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

- 算子功能：按indices指定的位置，从var中逐元素减去updates，并原地更新var，与TensorFlow的ScatterSub算子功能兼容。
- 计算公式：

  $$
  \text{output}[\text{indices}[j]] = \text{var}[\text{indices}[j]] - \text{updates}[j]
  $$

  - var是维度数量为P的张量。
  - indices是维度数量为Q的张量，shape为[d_0, ..., d_{Q-1}]，每个元素是var第一维上的下标。
  - updates的shape为indices的shape拼接var除第一维以外的各维，即[d_0, ..., d_{Q-1}, var.shape[1], ..., var.shape[P-1]]。
  - j遍历indices的全部维度。多条索引指向var的同一个位置时，在该位置上依次累减。
  - updates也支持标量Tensor，即维度数量为0，或者维度数量为1且元素个数为1。此时indices指定的所有位置都减去这个标量。
  - 示例：

    输入var为[[1, 2], [3, 4], [5, 6]]，indices为[2, 0]，updates为[[10, 11], [20, 21]]时，算子的计算结果为[[-19, -19], [3, 4], [-5, -5]]。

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
        <td>var</td>
        <td>输入</td>
        <td>待更新的张量，对应计算公式中的var。</td>
        <td>INT32、UINT8、INT8、FLOAT、FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>indices</td>
        <td>输入</td>
        <td>索引张量，对应计算公式中的indices。每个元素是var第一维上的下标。</td>
        <td>INT64、INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>updates</td>
        <td>输入</td>
        <td>更新值张量，对应计算公式中的updates，从var中indices指定的位置上减去。shape为indices的shape拼接var除第一维以外的各维，也支持标量Tensor。</td>
        <td>INT32、UINT8、INT8、FLOAT、FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>var</td>
        <td>输出</td>
        <td>更新后的张量，与输入var的shape和数据类型一致。</td>
        <td>INT32、UINT8、INT8、FLOAT、FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>use_locking</td>
        <td>属性</td>
        <td>是否使用锁保护更新操作，默认值为false。该属性不生效。</td>
        <td>BOOL</td>
        <td>-</td>
      </tr>
    </tbody></table>

## 约束说明

- updates的数据类型必须与var的数据类型一致。
- updates的维度数量必须等于indices的维度数量加var的维度数量减1；updates的前Q维（Q为indices的维度数量）与indices的shape一致，其余各维与var除第一维以外的shape一致。updates为标量Tensor时不需要满足该约束。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| 图模式调用 | [test_geir_scatter_sub](./examples/test_geir_scatter_sub.cpp) | 通过[算子IR](./op_graph/scatter_sub_proto.h)构图方式调用ScatterSub算子。 |
