# index_put_with_sort_v2

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                       |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                       |    √     |
| <term>Atlas A3系列产品</term>    |    ×     |
| <term>Atlas A2系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                              |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×      |

## 功能说明

- 算子功能：执行scatter操作，根据pos_idx的值循环对应的values，累加/替换到linear_index指向的self的位置。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
  <col style="width: 100px">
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
      <td>self</td>
      <td>输入/输出</td>
      <td>累加/替换操作的目的张量</td>
      <td>INT64、INT32、FLOAT、FLOAT16、BFLOAT16、DT_BF16、INT8、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>linear_index</td>
      <td>输入</td>
      <td>索引Tensor，指向self相应位置</td>
      <td>INT64、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>pos_idx</td>
      <td>输入</td>
      <td>索引Tensor，指向values相应位置</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>values</td>
      <td>输入</td>
      <td>累加/替换操作的源张量</td>
      <td>INT64、INT32、FLOAT、FLOAT16、BFLOAT16、DT_BF16、INT8、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indexed_sizes</td>
      <td>属性</td>
      <td>必选属性，从self第0维开始按前缀逐维标记是否参与索引，1表示参与，0表示不参与；长度必须为1至self的维度数，未列出的尾维按0处理。例如self为3维时，[1]等价于[1,0,0]</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>accumulate</td>
      <td>可选属性</td>
      <td>true表示累加，false表示替换，默认值为false</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- self的维度数必须为1至8，输出的shape与self相同。
- self、linear_index、pos_idx和values的每个维度大小必须大于0，不支持空Tensor。
- linear_index与pos_idx的shape必须完全相同。
- linear_index的元素是self的扁平化偏移，必须按非递减顺序排列，相同偏移对应的条目必须连续。
- pos_idx与排序后的linear_index条目一一对应，其元素值是该排序条目在原values中的位置，用于反映射到原values条目。
- self与values的数据类型必须相同。
- indexed_sizes的长度必须为1至self的维度数。
- 通过op_api进入IndexPutWithSortV2优化通路时，values需满足以下shape约束：
  - values的维度数不得小于rank(indices[0])，且values的前rank(indices[0])个维度与indices[0]对应维度相同或为1。
  - values的维度数不得小于rank(indices[0])与self未索引尾维数（rank(self)-indices.size()）之和，且values从第rank(indices[0])维开始的相应尾维与self对应维度相同或为1。
- GE图模式直调时，输入已是linear_index，不适用上述op_api原始indices[0]约束；本文示例的values首维等于linear_index的元素个数，尾维与self未索引尾维精确匹配，未据此声明其它GEIR广播组合已验证。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [IndexPutWithSortV2](../index_put_v2/op_api/aclnn_index_put_impl.cpp) | 通过[DeterministicProcess](../index_put_v2/docs/aclnnIndexPutImpl.md)接口方式调用index_put_with_sort_v2算子。 |
| GE图模式调用 | [950 GEIR Example](examples/test_geir_index_put_with_sort_v2.cpp) | 在Ascend 950PR&950DT系列产品上通过GE图模式调用，覆盖默认替换及accumulate=true的连续重复索引累加。该算子无独立op_graph proto，输入和属性定义见[示例本地REG_OP](examples/test_geir_index_put_with_sort_v2.cpp)。在仓库根目录执行`bash build.sh --run_example index_put_with_sort_v2 graph --soc=ascend950`可编译并运行该样例。 |
