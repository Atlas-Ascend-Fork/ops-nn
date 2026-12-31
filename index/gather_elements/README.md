# GatherElements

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

获取输入Tensor indices产生的索引，确定输入Tensor input的元素生成对应输入Tensor indices位置的输出Tensor output。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1250px"><colgroup>
  <col style="width: 60px">
  <col style="width: 60px">
  <col style="width: 150px">
  <col style="width: 150px">
  <col style="width: 60px">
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
      <td>待聚集的输入Tensor。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64、BOOL、DOUBLE、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT8_E8M0</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>index</td>
      <td>输入</td>
      <td>聚集索引Tensor，其元素值表示x沿dim轴取值的下标。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出Tensor，shape与index一致，元素取自x中对应下标位置的值。</td>
      <td>同x。</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>可选属性</td>
      <td>索引所在的维度，取值范围[-x.dim(), x.dim()-1]，默认值为0。</td>
      <td>Int</td>
      <td>-</td>
    </tr>
  </tbody></table>

- x、y的数据类型为DOUBLE时，仅AICPU实现支持。

## 约束说明

无

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|--------------|--------------|--------------|
| 图模式调用 | [test_geir_gather_elements](./examples/test_geir_gather_elements.cpp) | 通过GEIR图模式构造GatherElements算子节点完成调用。 |
| aclnn调用 | [aclnnGather](../gather_elements_v2/docs/aclnnGather.md) | GatherElements作为aclnnGather复合接口在Ascend 950PR&950DT系列产品上的内部分派算子，用户侧通过aclnnGather接口间接调用。 |
