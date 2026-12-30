<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# RepeatInterleave

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Ascend 950PR&950DT系列产品 | √ |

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

- repeats只能为0D/1D tensor。如果为1D tensor，长度必须为1或指定维度的大小。未指定维度时，长度必须为1或x的元素总数。
- repeats tensor中的值必须为自然数。
- aclnn接口默认为确定性实现。
- Ascend 950（`DAV_3510`）上的标量 `repeats` 快路径按元素字节宽度（1/2/4/8 字节）通用化支持连续密排输入（1D–8D）以及满足视图边界校验的转置视图直写；其余场景自动回退常规实现，并由 [check_repeat_interleave_fast.py](./tests/st/arch35/check_repeat_interleave_fast.py) 覆盖多数据类型与非对齐边界校验。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_repeat_interleave](./examples/test_aclnn_repeat_interleave.cpp) | 通过[aclnnRepeatInterleave](./docs/aclnnRepeatInterleave.md)接口方式调用RepeatInterleave算子（flatten后按repeats逐元素重复）。 |
| aclnn调用 | [test_aclnn_repeat_interleave_int](./examples/test_aclnn_repeat_interleave_int.cpp) | 通过[aclnnRepeatInterleaveInt](./docs/aclnnRepeatInterleaveInt.md)接口方式调用RepeatInterleave算子（flatten后按标量repeats重复）。 |
| aclnn调用 | [test_aclnn_repeat_interleave_int_with_dim](./examples/test_aclnn_repeat_interleave_int_with_dim.cpp) | 通过[aclnnRepeatInterleaveIntWithDim](./docs/aclnnRepeatInterleaveIntWithDim.md)接口方式调用RepeatInterleave算子（按dim维度按标量repeats重复）。 |
| aclnn调用 | [test_aclnn_repeat_interleave_tensor](./examples/test_aclnn_repeat_interleave_tensor.cpp) | 通过[aclnnRepeatInterleaveTensor](./docs/aclnnRepeatInterleaveTensor.md)接口方式调用RepeatInterleave算子（针对repeats第i个元素，将i重复repeats[i]次）。 |
| aclnn调用 | [test_aclnn_repeat_interleave_with_dim](./examples/test_aclnn_repeat_interleave_with_dim.cpp) | 通过[aclnnRepeatInterleaveWithDim](./docs/aclnnRepeatInterleaveWithDim.md)接口方式调用RepeatInterleave算子（按dim维度按repeats逐元素重复）。 |
| 图模式调用 | [test_geir_repeat_interleave](./examples/test_geir_repeat_interleave.cpp) | 通过[算子IR](./op_graph/repeat_interleave_proto.h)构图方式调用RepeatInterleave算子。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| [递归智核](https://gitcode.com/gcw_DuyTZGvf) | 递归智核 | RepeatInterleave | 2026/12/28 | 新增 Ascend 950PR 连续密排快路径、视图直写优化、单元测试与精度验证 |
