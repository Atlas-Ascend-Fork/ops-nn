# UniqueDim

## 产品支持情况

| 产品 | 是否支持 |
| :---- | :----: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：对输入张量`x`沿指定维度`dim`的切片进行去重，输出去重后的张量`y`，并可按需输出每个输入切片在`y`中的索引`idx`以及每个去重切片的出现次数`count`。
- 计算公式：

  设输入张量`x`沿`dim`维的切片集合为$X_i$，去重后的唯一切片集合按升序排列为$Y_k$：

  $$
  Y_k = \operatorname{Unique}(X_i,\ \text{dim})
  $$

  $$
  \text{idx}[i] = k \quad \text{当}\ X_i = Y_k
  $$

  $$
  \text{count}[k] = \sum_{i} \mathbf{1}[X_i = Y_k]
  $$

  其中浮点切片按全序比较：有限值按大小升序排列，NaN排在有限值之后；包含NaN的切片不参与去重；-0.0与+0.0视为相等。

## 参数说明

<table style="table-layout: fixed; width: 1200px">
  <colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 500px">
    <col style="width: 300px">
    <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>待去重的输入张量，沿dim维切分为多个切片后进行比较和去重。</td>
      <td>UINT8、INT8、UINT16、INT16、UINT32、INT32、UINT64、INT64、DOUBLE、FLOAT、FLOAT16、BFLOAT16、BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>去重后的张量，与x维度数相同，dim维长度替换为去重后的切片数量numOut。</td>
      <td>与x一致</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>idx</td>
      <td>输出</td>
      <td>输入切片的逆映射索引；return_inverse为true时shape为[numInp]，为false时返回shape为[1]的占位输出，内容未定义。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>count</td>
      <td>输出</td>
      <td>每个唯一切片在输入中出现的次数；return_counts为true时shape为[numOut]，为false时返回shape为[1]的占位输出，内容未定义。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>属性</td>
      <td>去重维度，默认值为0；支持负索引归一化；当前图模式infershape仅接受dim=0。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sorted</td>
      <td>属性</td>
      <td>是否对去重结果排序，默认值为true；当前实现始终按升序输出去重结果，该属性不改变排序行为。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>return_inverse</td>
      <td>属性</td>
      <td>是否输出逆映射索引idx，默认值为false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>return_counts</td>
      <td>属性</td>
      <td>是否输出去重切片的出现次数count，默认值为false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 输入`x`的维度数不超过8，所有Tensor数据格式仅支持ND；numInp为输入切片数量（即x在dim维的长度），numOut为去重后的切片数量。
- `sorted`属性默认值为true，当前实现始终按升序输出去重结果；含NaN的切片不参与去重，且NaN排在有限值之后；-0.0与+0.0视为相等。
- 输出shape：`y`与`x`维度数相同，dim维为去重后的切片数量numOut；`idx`在return_inverse为true时为[numInp]，否则为[1]占位输出；`count`在return_counts为true时为[numOut]，否则为[1]占位输出。
- 当`x`为空张量或`dim`维长度为0时，输出为空张量。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :---- | :---- | :---- |
| 图模式 | - | 当前仓库未提供独立构图样例；可通过[算子定义](op_host/unique_dim_def.cpp)注册调用UniqueDim算子。 |
