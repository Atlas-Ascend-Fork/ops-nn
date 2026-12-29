# aclnnDynamicBlockHiF4Quant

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

- 接口功能：对输入Tensor沿-1轴和-2轴进行动态分块HiFloat4量化，基本块粒度为64。输入`x`按64个元素块计算Ea（E6M2）、Eb（E1M0）、Ec（E1M0）三级缩放因子，输出打包存储的HiFloat4结果`y`（S1P2格式）及两个方向的缩放因子`scale1`、`scale2`。
- 计算公式：$y, scale1, scale2 = \operatorname{HiF4BlockQuant}(x, round\_mode, scale\_alg)$。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用`aclnnDynamicBlockHiF4QuantGetWorkspaceSize`接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用`aclnnDynamicBlockHiF4Quant`接口执行计算。

```cpp
aclnnStatus aclnnDynamicBlockHiF4QuantGetWorkspaceSize(
  const aclTensor* x,
  char*            round_mode,
  int64_t          scale_alg,
  aclTensor*       y,
  aclTensor*       scale1,
  aclTensor*       scale2,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```cpp
aclnnStatus aclnnDynamicBlockHiF4Quant(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

## aclnnDynamicBlockHiF4QuantGetWorkspaceSize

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
      <td><ul><li>支持空Tensor。</li><li>维度范围为[2, 7]，-1轴和-2轴长度需为64的倍数。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>round_mode（char*）</td>
      <td>输入</td>
      <td>指定量化舍入模式。</td>
      <td><ul><li>仅支持"rint"和"trunc"。</li><li>不能传入空指针。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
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
      <td>scale1（aclTensor*）</td>
      <td>输出</td>
      <td>沿-1轴方向的三级缩放因子输出Tensor，对应公式中的scale1。</td>
      <td><ul><li>支持空Tensor。</li><li>shape需满足约束说明中的要求。</li></ul></td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
      <td>rank(x)+1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale2（aclTensor*）</td>
      <td>输出</td>
      <td>沿-2轴方向的三级缩放因子输出Tensor，对应公式中的scale2。</td>
      <td><ul><li>支持空Tensor。</li><li>shape需满足约束说明中的要求。</li></ul></td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
      <td>rank(x)+1</td>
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
      <td>传入的x、round_mode、y、scale1或scale2是空指针。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>x的数据类型不在支持范围内（仅支持FLOAT16、BFLOAT16）。</td>
    </tr>
    <tr>
      <td>y、scale1或scale2的数据类型不在支持范围内（y仅支持HIFLOAT4，scale1和scale2仅支持HIFLOAT4_SCALE）。</td>
    </tr>
    <tr>
      <td>y的shape与x不一致。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="4">561002</td>
      <td>round_mode不是"rint"或"trunc"。</td>
    </tr>
    <tr>
      <td>scale_alg不是0或1。</td>
    </tr>
    <tr>
      <td>x的维度数不在[2, 7]范围内，或-1轴和-2轴长度不是64的倍数。</td>
    </tr>
    <tr>
      <td>y的shape与x不一致，或scale1、scale2的shape不满足约束说明中的要求。</td>
    </tr>
  </tbody></table>

## aclnnDynamicBlockHiF4Quant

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnDynamicBlockHiF4QuantGetWorkspaceSize获取。</td>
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

- `x`的维度范围为[2, 7]，-1轴和-2轴长度均需为64的倍数。
- `y`的shape需与`x`一致，`y`为HIFLOAT4格式（S1P2），每2个4-bit元素打包为1个UINT8字节。
- `scale1`的`rank`为`rank(x)+1`，`scale1.shape[:-2] = x.shape[:-1]`，`scale1.shape[-2] = x.shape[-1] / 64`，`scale1.shape[-1] = 1`。
- `scale2`的`rank`为`rank(x)+1`，`scale2.shape[:-3] = x.shape[:-2]`，`scale2.shape[-3] = x.shape[-2] / 64`，`scale2.shape[-2] = x.shape[-1]`，`scale2.shape[-1] = 1`。
- `round_mode`仅支持"rint"和"trunc"；`scale_alg`仅支持0或1。

## 调用示例

示例代码如下，仅供参考，完整样例参见[test_aclnn_dynamic_block_hi_f4_quant.cpp](../../../quant/dynamic_block_hi_f4_quant/examples/arch92/test_aclnn_dynamic_block_hi_f4_quant.cpp)；具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include "aclnnop/aclnn_dynamic_block_hi_f4_quant.h"

// 构造输入x、输出y、scale1和scale2，并设置round_mode和scale_alg
char round_mode[] = "rint";
int64_t scale_alg = 0;
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;

// 调用第一段接口获取workspaceSize与executor
aclnnStatus ret = aclnnDynamicBlockHiF4QuantGetWorkspaceSize(
    x, round_mode, scale_alg, y, scale1, scale2, &workspaceSize, &executor);

// 根据workspaceSize申请Device侧内存后调用第二段接口执行计算
ret = aclnnDynamicBlockHiF4Quant(workspaceAddr, workspaceSize, executor, stream);
```
