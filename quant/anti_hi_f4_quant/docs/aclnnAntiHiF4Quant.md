# aclnnAntiHiF4Quant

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

- 接口功能：对打包存储的HiFloat4（HiF4，S1P2格式，4-bit）输入Tensor执行反量化。输入`x`每2个HiFloat4元素占用1个UINT8字节；`scale`提供Ea（E6M2）、Eb（E1M0）、Ec（E1M0）三级缩放因子；按`dstType`指定的数据类型输出高精度浮点结果。
- 计算公式：$y = \operatorname{dequant}(x, scale)$。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用`aclnnAntiHiF4QuantGetWorkspaceSize`接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用`aclnnAntiHiF4Quant`接口执行计算。

```cpp
aclnnStatus aclnnAntiHiF4QuantGetWorkspaceSize(
  const aclTensor* x,
  const aclTensor* scale,
  int64_t          dstType,
  aclTensor*       y,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```cpp
aclnnStatus aclnnAntiHiF4Quant(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

## aclnnAntiHiF4QuantGetWorkspaceSize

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
      <td>待反量化的HiFloat4输入Tensor，对应公式中的x。</td>
      <td><ul><li>支持空Tensor。</li><li>不支持非连续Tensor，需为连续Tensor。</li><li>维度范围为[2, 7]，且各维长度需大于0。</li></ul></td>
      <td>HIFLOAT4</td>
      <td>ND</td>
      <td>2-7</td>
      <td>×</td>
    </tr>
    <tr>
      <td>scale（const aclTensor*）</td>
      <td>输入</td>
      <td>输入的三级缩放因子Tensor，对应公式中的scale。</td>
      <td><ul><li>支持空Tensor。</li><li>不支持非连续Tensor，需为连续Tensor。</li><li>shape需满足约束说明中的要求。</li></ul></td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
      <td>3-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>dstType（int64_t）</td>
      <td>输入</td>
      <td>指定输出y的数据类型。</td>
      <td><ul><li>仅支持1（FLOAT16）和27（BFLOAT16）。</li><li>需与y的数据类型对应。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y（aclTensor*）</td>
      <td>输出</td>
      <td>反量化结果Tensor，对应公式中的y。</td>
      <td><ul><li>支持空Tensor。</li><li>shape需与x一致。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>与x一致</td>
      <td>√</td>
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
      <td>传入的x、scale或y是空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>dstType不是1或27。</td>
    </tr>
    <tr>
      <td>x、scale或y的数据类型不在支持范围内，或y的数据类型与dstType不一致。</td>
    </tr>
    <tr>
      <td>y的shape与x不一致。</td>
    </tr>
    <tr>
      <td>x或scale不是连续Tensor。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="4">561002</td>
      <td>x的维度数不在[2, 7]范围内，或存在维度不大于0。</td>
    </tr>
    <tr>
      <td>x的-1轴或-2轴长度不是64的倍数。</td>
    </tr>
    <tr>
      <td>scale的维度数不在[3, 8]范围内，或scale的shape不满足约束说明中的形状要求。</td>
    </tr>
    <tr>
      <td>无法根据x和scale的shape确定量化轴（PER_CHANNEL或PER_HEAD）。</td>
    </tr>
  </tbody></table>

## aclnnAntiHiF4Quant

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnAntiHiF4QuantGetWorkspaceSize获取。</td>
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

- `x`的维度范围为[2, 7]，各维长度需大于0。
- `x`的最后一维和倒数第二维长度均需为64的倍数。
- `scale`的维度范围为[3, 8]，且`rank(scale) = rank(x) + 1`；`scale`最后一维固定为1，前`rank(x)-2`维与`x`对应维一致。
- PER_CHANNEL模式：`scale[-2] = x[-1] / 64`且`scale[-3] = x[-2]`；PER_HEAD模式：`scale[-2] = x[-1]`且`scale[-3] = x[-2] / 64`。
- `x`、`scale`需为连续Tensor；`y`的shape需与`x`一致。
- `dstType`仅支持1（FLOAT16）和27（BFLOAT16），且`y`的数据类型需与`dstType`对应。

## 调用示例

示例代码如下，仅供参考，完整样例参见[test_aclnn_anti_hif4_quant.cpp](../../../quant/anti_hi_f4_quant/examples/arch92/test_aclnn_anti_hif4_quant.cpp)；具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include "aclnnop/aclnn_anti_hi_f4_quant.h"

// 构造输入x、scale和输出y，并设置dstType（1表示FLOAT16，27表示BFLOAT16）
int64_t dstType = 1;
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;

// 调用第一段接口获取workspaceSize与executor
aclnnStatus ret = aclnnAntiHiF4QuantGetWorkspaceSize(
    x, scale, dstType, y, &workspaceSize, &executor);

// 根据workspaceSize申请Device侧内存后调用第二段接口执行计算
ret = aclnnAntiHiF4Quant(workspaceAddr, workspaceSize, executor, stream);
```
