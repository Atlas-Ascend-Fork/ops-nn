# aclnnDynamicHiF4Quant

## 产品支持情况

<!-- npu="960" id1 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id7 -->

## 功能说明

- 接口功能：对输入Tensor沿指定轴（-1或-2）进行动态HiFloat4量化，量化粒度为64。输入`x`按64个元素分块，为每个块计算Ea（E6M2）、Eb（E1M0）、Ec（E1M0）三级缩放因子，输出打包存储的HiFloat4结果`y`（S1P2格式）和三级缩放因子`scale`。
- 计算公式：$y, scale = \operatorname{HiF4Quant}(x, axis, scaleAlg)$。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用`aclnnDynamicHiF4QuantGetWorkspaceSize`接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用`aclnnDynamicHiF4Quant`接口执行计算。

```cpp
aclnnStatus aclnnDynamicHiF4QuantGetWorkspaceSize(
  const aclTensor* x,
  int64_t          axis,
  int64_t          scaleAlg,
  aclTensor*       y,
  aclTensor*       scale,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```cpp
aclnnStatus aclnnDynamicHiF4Quant(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

## aclnnDynamicHiF4QuantGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 220px">
  <col style="width: 110px">
  <col style="width: 250px">
  <col style="width: 330px">
  <col style="width: 190px">
  <col style="width: 100px">
  <col style="width: 160px">
  <col style="width: 150px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x（const aclTensor*）</td>
      <td>输入</td>
      <td>待量化的输入Tensor，对应公式中的x。</td>
      <td><ul><li>支持空Tensor。</li><li>维度范围为[2, 7]，shape约束见约束说明。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>axis（int64_t）</td>
      <td>输入</td>
      <td>指定量化轴。</td>
      <td><ul><li>仅支持-1或-2（或等价的正索引：x维数-1、x维数-2）。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg（int64_t）</td>
      <td>输入</td>
      <td>指定缩放因子的计算算法。</td>
      <td><ul><li>仅支持0（标准阈值）或1（放宽阈值）。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y（aclTensor*）</td>
      <td>输出</td>
      <td>量化后的HiFloat4输出Tensor，对应公式中的y。</td>
      <td><ul><li>支持空Tensor。</li><li>shape需与x一致。</li></ul></td>
      <td>HIFLOAT4</td>
      <td>ND</td>
      <td>与x一致</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale（aclTensor*）</td>
      <td>输出</td>
      <td>三级缩放因子输出Tensor，对应公式中的scale。</td>
      <td><ul><li>支持空Tensor。</li><li>不支持非连续Tensor，需为连续Tensor。</li><li>shape需满足约束说明中的要求。</li></ul></td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
      <td>rank(x)+1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回算子执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口会检查入参并执行tiling。tiling校验失败时返回`ACLNN_ERR_INNER_TILING_ERROR`（561002）。

  <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
  <col style="width: 253px">
  <col style="width: 126px">
  <col style="width: 677px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的x、y或scale是空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>x的数据类型不在支持范围内（仅支持FLOAT16、BFLOAT16）。</td>
    </tr>
    <tr>
      <td>y或scale的数据类型不在支持范围内（y仅支持HIFLOAT4，scale仅支持HIFLOAT4_SCALE）。</td>
    </tr>
    <tr>
      <td>y的shape与x不一致。</td>
    </tr>
    <tr>
      <td>scale不是连续Tensor。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="4">561002</td>
      <td>x的维度数不在[2, 7]范围内，或x的最后一维不是偶数。</td>
    </tr>
    <tr>
      <td>axis不是-1或-2。</td>
    </tr>
    <tr>
      <td>scaleAlg不是0或1。</td>
    </tr>
    <tr>
      <td>x的量化轴长度不是64的倍数，或scale的shape不满足约束说明中的要求。</td>
    </tr>
  </tbody></table>

## aclnnDynamicHiF4Quant

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnDynamicHiF4QuantGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>算子执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- `x`的维度范围为[2, 7]，最后一维需为偶数。
- `axis`仅支持-1或-2（或等价的正索引：`x`的维数-1、`x`的维数-2）。
- `axis=-1`时，`x`的最后一维长度需为64的倍数；`axis=-2`时，`x`的倒数第二维和最后一维长度均需为64的倍数。
- `scale`的`rank`为`rank(x)+1`，最后一维固定为1；`axis=-1`时`scale[-2] = x[-1] / 64`，`axis=-2`时`scale[-3] = x[-2] / 64`且`scale[-2] = x[-1]`，其余维度与`x`一致。
- `y`的shape需与`x`一致；`scale`需为连续Tensor。
- `scaleAlg`仅支持0（标准阈值）或1（放宽阈值）。

## 调用示例

示例代码如下，仅供参考，完整样例参见[test_aclnn_dynamic_hi_f4_quant.cpp](../../../quant/dynamic_hi_f4_quant/examples/arch92/test_aclnn_dynamic_hi_f4_quant.cpp)；具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include "aclnnop/aclnn_dynamic_hi_f4_quant.h"

// 构造输入x、输出y和scale；示例中沿最后一轴量化，axis=-1，scaleAlg=0
int64_t axis = -1;
int64_t scaleAlg = 0;
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;

// 调用第一段接口获取workspaceSize与executor
aclnnStatus ret = aclnnDynamicHiF4QuantGetWorkspaceSize(
    x, axis, scaleAlg, y, scale, &workspaceSize, &executor);

// 根据workspaceSize申请Device侧内存后调用第二段接口执行计算
ret = aclnnDynamicHiF4Quant(workspaceAddr, workspaceSize, executor, stream);
```
