# aclnnAddRmsNormHiF4Quant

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

- 接口功能：RmsNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。HiF4（HiFloat4）量化采用三层分层缩放架构（Block=64 + Sub-block=8 + Micro-block=4），对输入数据进行4bit浮点动态量化。AddRmsNormHiF4Quant算子将RmsNorm前的Add算子和RmsNorm归一化输出与HiF4量化融合起来，减少搬入搬出操作。对RmsNorm输出在尾轴维度上按64个元素为一组（Block），计算三层缩放因子Ea/Eb/Ec，将归一化后的数据量化为S1P2格式的HiFloat4元素。
- 计算公式：

  $$
  x=x_{1}+x_{2}
  $$

  $$
  y = \operatorname{RmsNorm}(x)=\frac{x}{\operatorname{Rms}(\mathbf{x})}\cdot gamma+beta, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

  其中，$n$为归一化轴（尾轴）的元素个数，$x_i$为$x$在归一化轴上的第$i$个元素。

  将RmsNorm输出y在尾轴维度上按64个元素为一组（Block），每个Block内的64个元素记为$V_{64}$，进行HiF4三层分层缩放量化。Eb/Ec比较阈值由`scaleAlg`选择：

  | scaleAlg | 策略 | thd_Eb | thd_Ec |
  | :---: | :--- | :---: | :---: |
  | 0 | mse_first | 4 | 2 |
  | 1 | unbiased | 3.75 | 1.875 |

  1. 每4个元素取最大绝对值：
     $$
     V_{max16}[k] = \max_{j=0}^{3}|V_{64}[4k+j]|, \quad k = 0,1,\ldots,15
     $$

  2. 每8个元素取最大绝对值：
     $$
     V_{max8}[m] = \max(V_{max16}[2m],\;V_{max16}[2m+1]), \quad m = 0,1,\ldots,7
     $$

  3. 计算Block Scale（Ea，E6M2格式，64元素共享）：
     $$
     SF = \max_{m=0}^{7}(V_{max8}[m]) \times \frac{1}{7}, \quad Ea = \text{Cast}_{e6m2}(SF)
     $$

  4. 计算Sub-block Scale（Eb，E1M0格式，8元素共享）：
     $$
     Eb[m] = \begin{cases}1, & V_{max8}[m] / Ea \geq thd_{Eb} \\ 0, & \text{otherwise}\end{cases}, \quad m = 0,1,\ldots,7
     $$

  5. 计算Micro-block Scale（Ec，E1M0格式，4元素共享）：
     $$
     Ec[k] = \begin{cases}1, & V_{max16}[k] \times 2^{-Eb[\lfloor k/2 \rfloor]} / Ea \geq thd_{Ec} \\ 0, & \text{otherwise}\end{cases}, \quad k = 0,1,\ldots,15
     $$

  6. 量化输出（$V_i$为$V_{64}$中逐元素的值）：
     $$
     yOut_i = \text{SatCast}_{s1p2}(V_i \times 2^{-Ec} \times 2^{-Eb} / Ea), \quad \text{溢出饱和}
     $$

  输出scale组装：每个Block的scale为HIFLOAT4_SCALE类型，由Ea（E6M2）、Eb（8-bit packed）、Ec（16-bit packed）组合编码，共4字节。

  三层缩放因子格式：

  | 缩放因子 | 格式 | 位宽 | 共享粒度 |
  | :---: | :---: | :---: | :---: |
  | Ea (Block Scale) | E6M2 | 8-bit | 64元素共享 |
  | Eb (Sub-block Scale) | E1M0 | 1-bit | 8元素共享 |
  | Ec (Micro-block Scale) | E1M0 | 1-bit | 4元素共享 |

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用`aclnnAddRmsNormHiF4QuantGetWorkspaceSize`接口获取计算所需的workspace大小以及包含算子计算流程的执行器，再调用`aclnnAddRmsNormHiF4Quant`接口执行计算。

```Cpp
aclnnStatus aclnnAddRmsNormHiF4QuantGetWorkspaceSize(
  const aclTensor *x1,
  const aclTensor *x2,
  const aclTensor *gamma,
  const aclTensor *beta,
  double           epsilon,
  bool             outputRstd,
  int64_t          scaleAlg,
  aclTensor       *yOut,
  aclTensor       *xOut,
  aclTensor       *scaleOut,
  aclTensor       *rstdOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnAddRmsNormHiF4Quant(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnAddRmsNormHiF4QuantGetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
    <col style="width: 170px">
    <col style="width: 120px">
    <col style="width: 271px">
    <col style="width: 330px">
    <col style="width: 223px">
    <col style="width: 101px">
    <col style="width: 190px">
    <col style="width: 145px">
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
      <td>x1（aclTensor*）</td>
      <td>输入</td>
      <td>表示归一化过程中源数据张量。对应公式中的x1。</td>
      <td><ul><li>支持空Tensor。</li><li>具体约束详见约束说明。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x2（aclTensor*）</td>
      <td>输入</td>
      <td>表示归一化过程中源数据张量。对应公式中的x2。</td>
      <td><ul><li>支持空Tensor。</li><li>shape和数据类型需要与x1保持一致。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gamma（aclTensor*）</td>
      <td>输入</td>
      <td>表示归一化过程中权重张量。对应公式中的gamma。</td>
      <td><ul><li>支持空Tensor。</li><li>shape只能为一维，需要与x1最后一维维度匹配。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>beta（aclTensor*）</td>
      <td>输入</td>
      <td>表示归一化过程中偏置项。对应公式中的beta。</td>
      <td><ul><li>支持空Tensor。</li><li>可选参数，支持传入空指针。</li><li>如果提供，shape和数据类型需要与gamma保持一致。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>epsilon（double）</td>
      <td>输入</td>
      <td>表示添加到分母中的值，以确保数值稳定。对应公式中的epsilon。</td>
      <td><ul><li>必须为float32精度下的有限正数，建议传入较小正数，如1e-6。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outputRstd（bool）</td>
      <td>输入</td>
      <td>表示指定是否输出有效的rstdOut。</td>
      <td><ul><li>支持True和False。</li><li>当outputRstd为False时，rstdOut为无效输出，支持传入空指针。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg（int64_t）</td>
      <td>输入</td>
      <td>HiF4 Eb/Ec缩放因子比较阈值选择。</td>
      <td><ul><li>仅支持0和1。</li><li>0=mse_first（有偏，建议PTQ推理场景使用）；1=unbiased（无偏，建议训练场景使用）。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut（aclTensor*）</td>
      <td>输出</td>
      <td>表示归一化并HiF4量化后的结果，S1P2格式量化输出。</td>
      <td><ul><li>支持空Tensor。</li><li>shape需要与输入x1一致。</li></ul></td>
      <td>HIFLOAT4</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>xOut（aclTensor*）</td>
      <td>输出</td>
      <td>表示x1和x2的和，对应公式中的x。</td>
      <td><ul><li>支持空Tensor。</li><li>shape和数据类型需要与输入x1一致。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scaleOut（aclTensor*）</td>
      <td>输出</td>
      <td>表示每个分组对应的三层缩放因子打包输出（每Block 4字节：Ea + Eb + Ec打包）。</td>
      <td><ul><li>支持空Tensor。</li><li>shape为x1的shape在尾轴替换为ceil(x1尾轴/64)，末尾追加维1，即rank比x1多1。</li><li>具体计算过程见约束说明。</li></ul></td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>rstdOut（aclTensor*）</td>
      <td>输出</td>
      <td>表示归一化后的标准差的倒数。对应公式中Rms(x)的倒数。</td>
      <td><ul><li>支持空Tensor。</li><li>当outputRstd为True时，shape与入参x1的shape前几维保持一致，前几维指x1的维度减去gamma的维度，表示不需要norm的维度，最后一维为1。</li><li>当outputRstd为False时，rstdOut为无效输出，支持传入空指针。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1-7</td>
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

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed;width: 1170px"><colgroup>
  <col style="width: 268px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>码值</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_NULLPTR</td>
      <td rowspan="2">161001</td>
      <td>传入的x1、x2、gamma、yOut、xOut和scaleOut是空指针。</td>
    </tr>
    <tr>
      <td>当outputRstd为True时，传入rstdOut是空指针。</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>scaleAlg不是0或1。</td>
    </tr>
    <tr>
      <td>epsilon不是float32精度下的有限正数。</td>
    </tr>
    <tr>
      <td>输入x1、x2、gamma、beta(若存在)或输出yOut、xOut、scaleOut的数据类型不在支持范围之内，或x2与x1、beta与gamma、xOut与x1的数据类型不一致。</td>
    </tr>
    <tr>
      <td>输入x1的维度数不在1-7范围内，或输入x2的shape与x1不一致。</td>
    </tr>
    <tr>
      <td>gamma、beta(若存在)的维度数不为1，或轴长不等于x1的尾轴大小。</td>
    </tr>
    <tr>
      <td>当outputRstd为True时，rstdOut的数据类型不为FLOAT32。</td>
    </tr>
  </tbody></table>

## aclnnAddRmsNormHiF4Quant

- **参数说明**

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnAddRmsNormHiF4QuantGetWorkspaceSize获取。</td>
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

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- **数据格式说明**

  所有输入输出Tensor的数据格式推荐使用ND格式，其他数据格式会由框架默认转换成ND格式进行处理。

- **各产品型号支持数据类型说明**

  <!-- npu="960" id8 -->
  - <term>Ascend 960DT系列产品</term>：
    - `x1`、`x2`、`xOut`为FLOAT16，`gamma`与`beta`（若存在）同为FLOAT16或同为FLOAT32，`yOut`为HIFLOAT4，`scaleOut`为HIFLOAT4_SCALE，`rstdOut`为FLOAT32。
    - `x1`、`x2`、`xOut`为BFLOAT16，`gamma`与`beta`（若存在）同为BFLOAT16或同为FLOAT32，`yOut`为HIFLOAT4，`scaleOut`为HIFLOAT4_SCALE，`rstdOut`为FLOAT32。
  <!-- end id8 -->

- scaleOut的shape约束说明如下：
  - rank(scaleOut) = rank(x1) + 1。
  - scaleOut.shape[-2] = ceil(x1.shape[-1] / 64)。
  - scaleOut.shape[-1] = 1。
  - 其他维度与输入x1一致。

- x1的shape约束说明如下：
  - x1尾轴的值必须为64的倍数。
  - x1的维度数范围为1-7。

- 空Tensor说明：
  - 若x1仅尾轴长度为0且outputRstd为True，则rstdOut输出元素为NaN。

- 确定性计算：
  - aclnnAddRmsNormHiF4Quant默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <cstdint>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_add_rms_norm_hi_f4_quant.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d, msg: %s\n", ret, aclGetRecentErrMsg());
              return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // x1/x2: shape [2, 128], FP16
    // y_out: shape [2, 128], HIFLOAT4 (4bit packed, actual bytes = elements / 2)
    // x_out: shape [2, 128], FP16
    // scale_out: shape [2, 2, 1], HIFLOAT4_SCALE (4 bytes packed per block)
    // rstd_out: shape [2, 1], FLOAT32
    std::vector<int64_t> x1Shape = {2, 128};
    std::vector<int64_t> x2Shape = {2, 128};
    std::vector<int64_t> gammaShape = {128};
    std::vector<int64_t> yOutShape = {2, 128};
    std::vector<int64_t> xOutShape = {2, 128};
    std::vector<int64_t> scaleOutShape = {2, 2, 1};
    std::vector<int64_t> rstdOutShape = {2, 1};

    int64_t xTotal = GetShapeSize(x1Shape);
    int64_t gammaTotal = GetShapeSize(gammaShape);

    // Host data
    std::vector<aclFloat16> x1HostData(xTotal);
    std::vector<aclFloat16> x2HostData(xTotal);
    std::vector<aclFloat16> gammaHostData(gammaTotal);
    const aclFloat16 oneFp16 = aclFloatToFloat16(1.0f);
    for (int64_t i = 0; i < xTotal; i++) {
        x1HostData[i] = oneFp16;
        x2HostData[i] = oneFp16;
    }
    for (int64_t i = 0; i < gammaTotal; i++) {
        gammaHostData[i] = oneFp16;
    }

    // y: HIFLOAT4, 4bit packed, bytes = elementCount / 2
    int64_t yElementNum = GetShapeSize(yOutShape);
    size_t yBytes = yElementNum / 2;
    std::vector<uint8_t> yOutHostData(yBytes, 0);

    // xOut: FP16
    size_t xOutBytes = GetShapeSize(xOutShape) * sizeof(aclFloat16);
    std::vector<aclFloat16> xOutHostData(GetShapeSize(xOutShape));

    // scale: HIFLOAT4_SCALE, 4 bytes packed per block
    int64_t scaleTotal = GetShapeSize(scaleOutShape);
    size_t scaleBytes = scaleTotal * sizeof(uint32_t);
    std::vector<uint32_t> scaleOutHostData(scaleTotal, 0);

    // rstd: FLOAT32
    int64_t rstdTotal = GetShapeSize(rstdOutShape);
    size_t rstdBytes = rstdTotal * sizeof(float);
    std::vector<float> rstdOutHostData(rstdTotal, 0.0f);

    // Device memory and tensors
    void* x1DeviceAddr = nullptr;
    void* x2DeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;
    void* yOutDeviceAddr = nullptr;
    void* xOutDeviceAddr = nullptr;
    void* scaleOutDeviceAddr = nullptr;
    void* rstdOutDeviceAddr = nullptr;

    size_t xBytes = xTotal * sizeof(aclFloat16);
    size_t gammaBytes = gammaTotal * sizeof(aclFloat16);

    ret = aclrtMalloc(&x1DeviceAddr, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc x1 failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(x1DeviceAddr, xBytes, x1HostData.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy x1 failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&x2DeviceAddr, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc x2 failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(x2DeviceAddr, xBytes, x2HostData.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy x2 failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&gammaDeviceAddr, gammaBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc gamma failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(gammaDeviceAddr, gammaBytes, gammaHostData.data(), gammaBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy gamma failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&yOutDeviceAddr, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc yOut failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(yOutDeviceAddr, yBytes, yOutHostData.data(), yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy yOut failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&xOutDeviceAddr, xOutBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc xOut failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(xOutDeviceAddr, xOutBytes, xOutHostData.data(), xOutBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy xOut failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&scaleOutDeviceAddr, scaleBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc scaleOut failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(scaleOutDeviceAddr, scaleBytes, scaleOutHostData.data(), scaleBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy scaleOut failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&rstdOutDeviceAddr, rstdBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc rstdOut failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(rstdOutDeviceAddr, rstdBytes, rstdOutHostData.data(), rstdBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy rstdOut failed. ERROR: %d\n", ret); return ret);

    // Create aclTensor
    std::vector<int64_t> xStrides = {128, 1};
    std::vector<int64_t> gammaStrides = {1};
    std::vector<int64_t> yStrides = {128, 1};
    std::vector<int64_t> scaleStrides = {2, 1, 1};
    std::vector<int64_t> rstdStrides = {1, 1};

    aclTensor* x1 = aclCreateTensor(x1Shape.data(), x1Shape.size(), aclDataType::ACL_FLOAT16, xStrides.data(), 0,
                                    aclFormat::ACL_FORMAT_ND, x1Shape.data(), x1Shape.size(), x1DeviceAddr);
    CHECK_RET(x1 != nullptr, LOG_PRINT("aclCreateTensor x1 failed.\n"); return 1);

    aclTensor* x2 = aclCreateTensor(x2Shape.data(), x2Shape.size(), aclDataType::ACL_FLOAT16, xStrides.data(), 0,
                                    aclFormat::ACL_FORMAT_ND, x2Shape.data(), x2Shape.size(), x2DeviceAddr);
    CHECK_RET(x2 != nullptr, LOG_PRINT("aclCreateTensor x2 failed.\n"); return 1);

    aclTensor* gamma = aclCreateTensor(gammaShape.data(), gammaShape.size(), aclDataType::ACL_FLOAT16,
                                       gammaStrides.data(), 0, aclFormat::ACL_FORMAT_ND, gammaShape.data(),
                                       gammaShape.size(), gammaDeviceAddr);
    CHECK_RET(gamma != nullptr, LOG_PRINT("aclCreateTensor gamma failed.\n"); return 1);

    aclTensor* yOut = aclCreateTensor(yOutShape.data(), yOutShape.size(), aclDataType::ACL_HIFLOAT4, yStrides.data(), 0,
                                      aclFormat::ACL_FORMAT_ND, yOutShape.data(), yOutShape.size(), yOutDeviceAddr);
    CHECK_RET(yOut != nullptr, LOG_PRINT("aclCreateTensor yOut failed.\n"); return 1);

    aclTensor* xOut = aclCreateTensor(xOutShape.data(), xOutShape.size(), aclDataType::ACL_FLOAT16, xStrides.data(), 0,
                                      aclFormat::ACL_FORMAT_ND, xOutShape.data(), xOutShape.size(), xOutDeviceAddr);
    CHECK_RET(xOut != nullptr, LOG_PRINT("aclCreateTensor xOut failed.\n"); return 1);

    aclTensor* scaleOut = aclCreateTensor(scaleOutShape.data(), scaleOutShape.size(), aclDataType::ACL_HIFLOAT4_SCALE,
                                          scaleStrides.data(), 0, aclFormat::ACL_FORMAT_ND, scaleOutShape.data(),
                                          scaleOutShape.size(), scaleOutDeviceAddr);
    CHECK_RET(scaleOut != nullptr, LOG_PRINT("aclCreateTensor scaleOut failed.\n"); return 1);

    aclTensor* rstdOut = aclCreateTensor(rstdOutShape.data(), rstdOutShape.size(), aclDataType::ACL_FLOAT,
                                         rstdStrides.data(), 0, aclFormat::ACL_FORMAT_ND, rstdOutShape.data(),
                                         rstdOutShape.size(), rstdOutDeviceAddr);
    CHECK_RET(rstdOut != nullptr, LOG_PRINT("aclCreateTensor rstdOut failed.\n"); return 1);

    double epsilon = 1e-6;
    bool outputRstd = true;
    int64_t scaleAlg = 0;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnAddRmsNormHiF4QuantGetWorkspaceSize(x1, x2, gamma, nullptr, epsilon, outputRstd, scaleAlg, yOut, xOut,
                                                   scaleOut, rstdOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddRmsNormHiF4QuantGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnAddRmsNormHiF4Quant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddRmsNormHiF4Quant failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // Copy results
    std::vector<uint8_t> yResultData(yBytes, 0);
    ret = aclrtMemcpy(yResultData.data(), yBytes, yOutDeviceAddr, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy yOut failed. ERROR: %d\n", ret); return ret);

    std::vector<aclFloat16> xOutResultData(GetShapeSize(xOutShape));
    ret = aclrtMemcpy(xOutResultData.data(), xOutBytes, xOutDeviceAddr, xOutBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy xOut failed. ERROR: %d\n", ret); return ret);

    std::vector<uint32_t> scaleResultData(scaleTotal, 0);
    ret = aclrtMemcpy(scaleResultData.data(), scaleBytes, scaleOutDeviceAddr, scaleBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy scaleOut failed. ERROR: %d\n", ret); return ret);

    std::vector<float> rstdResultData(rstdTotal, 0.0f);
    ret = aclrtMemcpy(rstdResultData.data(), rstdBytes, rstdOutDeviceAddr, rstdBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy rstdOut failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("---- y result (HIFLOAT4 packed as uint8) ----\n");
    for (int64_t i = 0; i < std::min(static_cast<int64_t>(yBytes), int64_t(16)); i++) {
        LOG_PRINT("y[%ld] = 0x%02x\n", i, yResultData[i]);
    }
    LOG_PRINT("---- xOut result (FP16) ----\n");
    for (int64_t i = 0; i < std::min(static_cast<int64_t>(GetShapeSize(xOutShape)), int64_t(16)); i++) {
        LOG_PRINT("xOut[%ld] = 0x%04x\n", i, static_cast<uint16_t>(xOutResultData[i]));
    }
    LOG_PRINT("---- scale result (HIFLOAT4_SCALE, packed uint32) ----\n");
    for (int64_t i = 0; i < scaleTotal; i++) {
        LOG_PRINT("scale[%ld] = 0x%08x\n", i, scaleResultData[i]);
    }
    LOG_PRINT("---- rstd result (FLOAT32) ----\n");
    for (int64_t i = 0; i < rstdTotal; i++) {
        LOG_PRINT("rstd[%ld] = %f\n", i, rstdResultData[i]);
    }

    // Cleanup
    aclDestroyTensor(x1);
    aclDestroyTensor(x2);
    aclDestroyTensor(gamma);
    aclDestroyTensor(yOut);
    aclDestroyTensor(xOut);
    aclDestroyTensor(scaleOut);
    aclDestroyTensor(rstdOut);

    aclrtFree(x1DeviceAddr);
    aclrtFree(x2DeviceAddr);
    aclrtFree(gammaDeviceAddr);
    aclrtFree(yOutDeviceAddr);
    aclrtFree(xOutDeviceAddr);
    aclrtFree(scaleOutDeviceAddr);
    aclrtFree(rstdOutDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();

    return 0;
}
```
