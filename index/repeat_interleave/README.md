# RepeatInterleave

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                          |    √  |
| <term>Ascend 950PR&950DT系列产品</term>                          |    √  |
| <term>Atlas A3系列产品</term>    |    ×    |
| <term>Atlas A2系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×   |

## 功能说明

- 算子功能：将输入tensor按repeats中对应位置的次数重复。未指定重复维度时，先对输入tensor进行flatten，再与repeats一一对应重复；指定维度时，沿该维度对每个元素按repeats中对应次数重复。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1250px"><colgroup>
  <col style="width: 60px">
  <col style="width: 60px">
  <col style="width: 310px">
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
      <td>表示待被重复的输入tensor。</td>
      <td>UINT8、UINT16、UINT32、UINT64、INT8、INT16、INT32、INT64、BOOL、FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>repeats</td>
      <td>输入</td>
      <td>表示重复的次数。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示重复完成的输出tensor。</td>
      <td>UINT8、UINT16、UINT32、UINT64、INT8、INT16、INT32、INT64、BOOL、FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>可选属性</td>
      <td><ul><li>表示进行重复的维度。取值范围为[-n, n)，其中n为x的维度。</li><li>未指定该属性时，对输入tensor进行flatten后重复。</li></ul></td>
      <td>int64_t</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- repeats只能为0D/1D tensor。如果为1D tensor，那么repeats的size必须为1或x的元素个数。
- repeats tensor中的值必须为自然数。
- aclnn接口默认为确定性实现。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_repeat_interleave](./examples/test_aclnn_repeat_interleave.cpp) | 通过[aclnnRepeatInterleave](./docs/aclnnRepeatInterleave.md)接口方式调用RepeatInterleave算子（flatten后按repeats逐元素重复）。 |
| aclnn调用 | [test_aclnn_repeat_interleave_int](./examples/test_aclnn_repeat_interleave_int.cpp) | 通过[aclnnRepeatInterleaveInt](./docs/aclnnRepeatInterleaveInt.md)接口方式调用RepeatInterleave算子（flatten后按标量repeats重复）。 |
| aclnn调用 | [test_aclnn_repeat_interleave_int_with_dim](./examples/test_aclnn_repeat_interleave_int_with_dim.cpp) | 通过[aclnnRepeatInterleaveIntWithDim](./docs/aclnnRepeatInterleaveIntWithDim.md)接口方式调用RepeatInterleave算子（按dim维度按标量repeats重复）。 |
| aclnn调用 | [test_aclnn_repeat_interleave_tensor](./examples/test_aclnn_repeat_interleave_tensor.cpp) | 通过[aclnnRepeatInterleaveTensor](./docs/aclnnRepeatInterleaveTensor.md)接口方式调用RepeatInterleave算子（针对repeats第i个元素，将i重复repeats[i]次）。 |
| aclnn调用 | [test_aclnn_repeat_interleave_with_dim](./examples/test_aclnn_repeat_interleave_with_dim.cpp) | 通过[aclnnRepeatInterleaveWithDim](./docs/aclnnRepeatInterleaveWithDim.md)接口方式调用RepeatInterleave算子（按dim维度按repeats逐元素重复）。 |
| 图模式调用 | [test_geir_repeat_interleave](./examples/test_geir_repeat_interleave.cpp) | 通过[算子IR](./op_graph/repeat_interleave_proto.h)构图方式调用RepeatInterleave算子。 |
