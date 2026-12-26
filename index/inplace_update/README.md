# InplaceUpdate

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                     |     √    |
| <term>Ascend 950PR&950DT系列产品</term>                     |     √    |
| <term>Atlas A3系列产品</term>   |    √     |
| <term>Atlas A2系列产品</term>    |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                               |    ×     |
| <term>Atlas训练系列产品</term>                               |    ×     |

## 功能说明

- 算子功能：根据indices指定的行位置，将v中的对应行更新到x的副本中，通过输出y返回更新结果，输入x本身不被修改。

- 计算公式：

$$
y = x.copy();\quad y[\text{indices}[i], ...] = v[i, ...]
$$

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
      <td>输入张量，即公式中的x，作为行更新的数据源，其内容不被修改，支持rank>=1。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>int32类型的一维向量，指定要更新的索引。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>v</td>
      <td>输入</td>
      <td>更新值张量，与x同dtype，第0维大小等于indices的长度。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出张量，即公式中的y，为x的副本经indices指定行被v更新后的新张量，shape与x相同，dtype与x相同。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- x、v的数据类型必须相同（FLOAT16或FLOAT），indices的数据类型必须为INT32。
- x、v的维度数rank>=1；indices必须为一维张量；v.shape[0]必须等于indices的长度，x.shape[1:]必须等于v.shape[1:]。
- indices元素的取值范围为[0, x.shape[0])，越界元素（负值或大于等于x.shape[0]的值）将被静默跳过，不报错。
- 当indices中存在重复值时，重复行的更新结果非确定。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/test_geir_inplace_update.cpp">test_geir_inplace_update</a></td>
    <td>通过<a href="./op_graph/inplace_update_proto.h">算子IR</a>构图方式调用InplaceUpdate算子。</td>
  </tr>
</tbody>
</table>
