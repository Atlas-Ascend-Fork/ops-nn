# aclnnGroupedDynamicHiF4Quant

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

- 接口功能：对2维分组输入Tensor按`group_index`进行动态HiFloat4量化，量化粒度为64。输入`x`按64个元素分块计算Ea（E6M2）、Eb（E1M0）、Ec（E1M0）三级缩放因子，并结合`group_index`描述的分组结构输出打包存储的HiFloat4结果`y`（S1P2格式）和三级缩放因子`scale`。
- 计算公式：$y, scale = \operatorname{GroupedHiF4Quant}(x, group\_index, scale\_alg)$。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用`aclnnGroupedDynamicHiF4QuantGetWorkspaceSize`接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用`aclnnGroupedDynamicHiF4Quant`接口执行计算。

```cpp
aclnnStatus aclnnGroupedDynamicHiF4QuantGetWorkspaceSize(
  const aclTensor* x,
  const aclTensor* group_index,
  int64_t          scale_alg,
  aclTensor*       y,
  aclTensor*       scale,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```cpp
aclnnStatus aclnnGroupedDynamicHiF4Quant(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

## aclnnGroupedDynamicHiF4QuantGetWorkspaceSize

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
      <td>待量化的2维分组输入Tensor，对应公式中的x。</td>
      <td><ul><li>支持空Tensor。</li><li>仅支持2维。</li><li>最后一维需为偶数且为64的倍数。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>group_index（const aclTensor*）</td>
      <td>输入</td>
      <td>分组索引Tensor，对应公式中的group_index。</td>
      <td><ul><li>不支持空Tensor。</li><li>仅支持1维，shape为[groupNum]，groupNum需大于0。</li></ul></td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale_alg（int64_t）</td>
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
      <td><ul><li>支持空Tensor。</li><li>shape需满足约束说明中的要求。</li></ul></td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
      <td>[x.shape[0]/64 + group_index.shape[0], x.shape[1], 1]</td>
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
      <td>传入的x、group_index、y或scale是空指针。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>x的数据类型不在支持范围内（仅支持FLOAT16、BFLOAT16）。</td>
    </tr>
    <tr>
      <td>group_index的数据类型不是INT32。</td>
    </tr>
    <tr>
      <td>y或scale的数据类型不在支持范围内（y仅支持HIFLOAT4，scale仅支持HIFLOAT4_SCALE）。</td>
    </tr>
    <tr>
      <td>y的shape与x不一致。</td>
    </tr>
    <tr>
      <td>group_index为空Tensor。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="4">561002</td>
      <td>x的维度数不为2，或x的最后一维不是偶数或不是64的倍数。</td>
    </tr>
    <tr>
      <td>group_index的维度数不为1。</td>
    </tr>
    <tr>
      <td>scale的shape不满足约束说明中的要求。</td>
    </tr>
    <tr>
      <td>scale_alg不是0或1。</td>
    </tr>
  </tbody></table>

## aclnnGroupedDynamicHiF4Quant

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnGroupedDynamicHiF4QuantGetWorkspaceSize获取。</td>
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

- `x`仅支持2维，最后一维需为偶数且为64的倍数。
- `group_index`仅支持1维，shape为`[groupNum]`，`groupNum`需大于0，不支持空Tensor。
- `y`的shape需与`x`一致。
- `scale`的shape需满足：`scale.shape[0] = x.shape[0] / 64 + group_index.shape[0]`，`scale.shape[1] = x.shape[1]`，`scale.shape[2] = 1`。
- `scale_alg`仅支持0（标准阈值）或1（放宽阈值）。

## 调用示例

示例代码如下，仅供参考，完整样例参见[test_aclnn_grouped_dynamic_hi_f4_quant.cpp](../../../quant/grouped_dynamic_hi_f4_quant/examples/arch92/test_aclnn_grouped_dynamic_hi_f4_quant.cpp)；具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include "aclnnop/aclnn_grouped_dynamic_hi_f4_quant.h"

// 构造输入x、group_index、输出y和scale，并设置scale_alg
int64_t scale_alg = 0;
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;

// 调用第一段接口获取workspaceSize与executor
aclnnStatus ret = aclnnGroupedDynamicHiF4QuantGetWorkspaceSize(
    x, group_index, scale_alg, y, scale, &workspaceSize, &executor);

// 根据workspaceSize申请Device侧内存后调用第二段接口执行计算
ret = aclnnGroupedDynamicHiF4Quant(workspaceAddr, workspaceSize, executor, stream);
```
