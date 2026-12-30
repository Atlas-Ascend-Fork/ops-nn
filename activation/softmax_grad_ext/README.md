# SoftmaxGradExt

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

- 算子功能：Softmax反向传播的扩展融合算子。将上游梯度`grad`、正向Softmax输出`x1`和缩放因子`x2`作为输入，沿指定轴归约后计算输入梯度`y`。
- 计算公式：

  $$
  S = \operatorname{reduce\_sum}(\text{grad} \cdot x1,\ \text{axes},\ \text{keep\_dims})
  $$

  $$
  y = (\text{grad} \cdot x1 - x1 \cdot S) \cdot x2
  $$

  其中`reduce_sum`表示沿`axes`指定的轴求和，`keep_dims`控制是否保留被归约的维度。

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
      <td>grad</td>
      <td>输入</td>
      <td>反向传播的上游梯度，对应公式中的grad，shape需与x1一致。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x1</td>
      <td>输入</td>
      <td>正向Softmax输出，对应公式中的x1，shape需与grad一致。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>反向缩放因子，对应公式中的x2，可为标量或与grad相同shape的张量。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>反向计算的输出梯度，对应公式中的y，shape和数据类型需与grad一致。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axes</td>
      <td>属性</td>
      <td><ul><li>归约轴，对应公式中的axes；默认值为-1（Host OpDef入口），图模式入口默认值为1。</li><li>当前仅支持最后一维，图模式调用需显式设置为最后一维对应的轴号（如-1）。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keep_dims</td>
      <td>属性</td>
      <td><ul><li>是否保留被归约的维度，对应公式中的keep_dims。</li><li>默认值为true，当前仅支持true。</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## 约束说明

- `grad`、`x1`、`x2`、`y`的数据类型必须一致，均支持FLOAT、FLOAT16、BFLOAT16。
- 所有Tensor数据格式仅支持ND；`grad`和`x1`的shape必须一致；`x2`支持标量或与`grad`相同shape的张量。
- `grad`和`x1`支持2~6维；融合Pass场景下输入支持1~6维。
- 不支持动态shape场景。
- `axes`仅支持最后一维，`keep_dims`当前仅支持true。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :---- | :---- | :---- |
| 图模式 | [test_geir_softmax_grad_ext](examples/arch35/test_geir_softmax_grad_ext.cpp) | 通过[算子IR](op_graph/softmax_grad_ext_proto.h)构图方式调用SoftmaxGradExt算子。 |

## 参考资源

- [SoftmaxGradExtFusionPass](docs/SoftmaxGradExtFusionPass.md)
- [SoftmaxGradExtV2FusionPass](docs/SoftmaxGradExtV2FusionPass.md)
