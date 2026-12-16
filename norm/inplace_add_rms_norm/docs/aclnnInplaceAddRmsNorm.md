# aclnnInplaceAddRmsNorm

## 产品支持情况

<!-- npu="960" id1 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id7 -->

## 功能说明

- 接口功能：RmsNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。AddRmsNorm算子将RmsNorm前的Add算子融合起来，减少搬入搬出操作。
- 计算公式：

  $$
  x_i=x1Ref_i+x2Ref_i
  $$

  $$
  \operatorname{RmsNorm}(x_i)=\frac{1}{\operatorname{Rms}(\mathbf{x})} * x_i * gamma_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用`aclnnInplaceAddRmsNormGetWorkspaceSize`接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用`aclnnInplaceAddRmsNorm`接口执行计算。

```cpp
aclnnStatus aclnnInplaceAddRmsNormGetWorkspaceSize(
  aclTensor       *x1Ref,
  aclTensor       *x2Ref,
  const aclTensor *gamma,
  double           epsilon,
  const aclTensor *rstdOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnInplaceAddRmsNorm(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnInplaceAddRmsNormGetWorkspaceSize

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
      <td>x1Ref（aclTensor*）</td>
      <td>输入/输出</td>
      <td>表示用于Add计算的第一个输入和归一化后的最终输出结果。分别对应公式中的`x1Ref`和`RmsNorm(x)`。</td>
      <td><ul><li>不支持空Tensor。</li><li>支持转置、切片等非连续视图，但Tensor描述符须一致：storageDims须覆盖视图跨度，storageDims与strides不匹配的不一致描述符不支持。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x2Ref（aclTensor*）</td>
      <td>输入/输出</td>
      <td>表示用于Add计算的第二个输入和Add计算的结果。分别对应公式中的`x2Ref`和`x`。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape需要与`x1Ref`保持一致。</li><li>数据类型需要与`x1Ref`保持一致。</li><li>支持转置、切片等非连续视图，但Tensor描述符须一致：storageDims须覆盖视图跨度，storageDims与strides不匹配的不一致描述符不支持。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gamma（aclTensor*）</td>
      <td>输入</td>
      <td>表示RmsNorm的缩放因子（权重）。对应公式中的`gamma`。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape需要与`x1Ref`后几维保持一致，后几维为`x1Ref`需要norm的维度。</li><li>数据类型需要与`x1Ref`保持一致。</li><li>支持转置、切片等非连续视图，但Tensor描述符须一致：storageDims须覆盖视图跨度，storageDims与strides不匹配的不一致描述符不支持。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>epsilon（double）</td>
      <td>输入</td>
      <td>表示添加到分母中的值，以确保数值稳定。对应公式中的`epsilon`。</td>
      <td>取值需要为有限值且大于等于零，建议值为1e-6。`epsilon`以FLOAT32精度参与计算，绝对值小于FLOAT32最小非规格化数的负值会窄化为-0.0并按不小于0处理。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>rstdOut（aclTensor*）</td>
      <td>输出</td>
      <td>表示归一化后的标准差的倒数。对应公式中的`1/Rms(x)`。</td>
      <td><ul><li>不支持空Tensor。</li><li>维度数与`x1Ref`保持一致，其中不需要norm的维度（`x1Ref`的维度减去`gamma`的维度后的前几维）与`x1Ref`对应维度保持一致，需要norm的维度（与`gamma`维度数相同的后几维）均为1。`rstdOut` shape与`x1Ref` shape、`gamma` shape关系举例：若`x1Ref` shape为(2,3,4,8)，`gamma` shape为(8)，则`rstdOut` shape为(2,3,4,1)；若`x1Ref` shape为(2,3,4,8)，`gamma` shape为(4,8)，则`rstdOut` shape为(2,3,1,1)。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1-8</td>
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
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

  <!-- npu="310p" id8 -->
  - <term>Atlas推理系列产品</term>：
    - 参数`x1Ref`、`x2Ref`、`gamma`的数据类型不支持BFLOAT16。
    - 参数`rstdOut`在当前产品使用场景下无效。
  <!-- end id8 -->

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
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>如果传入参数是必选输入，输出或者必选属性，且是空指针，则返回161001。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>输入或输出的数据类型或数据格式不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>输入/输出的维度数（rank）不满足约束说明要求（如gamma与x1Ref需要归一化的维度不一致或rstdOut的维度数/前缀维/尾维与x1Ref、gamma的关系不成立），shape关系不满足约束说明中的要求（如x2Ref与x1Ref的shape不一致），epsilon取值为非有限值/负值，x1Ref、x2Ref、gamma、rstdOut中的部分Tensor为空而其余非空。</td>
    </tr>
  </tbody></table>

## aclnnInplaceAddRmsNorm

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnInplaceAddRmsNormGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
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

- `x1Ref`、`x2Ref`、`gamma`的数据类型必须一致。
- `x1Ref`、`x2Ref`、`gamma`、`rstdOut`的shape中每一维大小都不大于INT32的最大值2147483647。
- 输入shape不支持-1/-2动态维标记：图模式构图期传播的动态维度不构成运行时合法输入，具体shape各维必须大于等于0（0维场景见空Tensor说明，负值维度第一段接口返回561002）。
- 空Tensor说明：
  - 支持`x1Ref`、`x2Ref`、`gamma`、`rstdOut`**同时**为空Tensor（shape中存在0，不等同于空指针或标量）的场景：此时两段接口均返回成功且不执行计算（空转），输出不写入数据。
  <!-- npu="A3,910b,310p" id14 -->
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>、<term>Atlas推理系列产品</term>：除上述同时为空场景外，输入或输出任一维度为0时，第一段接口返回561002。
  <!-- end id14 -->
  <!-- npu="950,960" id15 -->
  - <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：支持非归一化维度均大于0、归一化维度含0的空归约场景——此时`x1Ref`、`x2Ref`、`gamma`为空Tensor（数据不写入），`rstdOut`非空且全部元素为NaN。非归一化维度含0时，`rstdOut`为空Tensor，两段接口均返回成功且不执行计算（空转），输出不写入数据。
  <!-- end id15 -->
- 边界值场景说明：
  - 当输入含Inf时，Inf按输入位置与归约行传播：`x1`/`x2`中的Inf按元素位置传播到`x2Ref`（Add结果）；`gamma`不参与残差与`rstdOut`的计算。
  - 残差（`x1`+`x2`）某行含Inf（或该行平方均值溢出为Inf）时，该行`rstdOut`为0，该行`x1Ref`的归一化结果在残差为Inf的位置为NaN，其余位置在`gamma`为有限值时为0、在`gamma`为Inf的位置为NaN；不含Inf的行不受影响。
  - 仅`gamma`含Inf（残差为有限值）时，`rstdOut`与`x2Ref`不受影响，`x1Ref`的归一化结果在对应位置为Inf。
  - 归约平方和以FLOAT32精度累加：当残差（`x1`+`x2`）的幅值超过约1.84e19（FLOAT32最大值的平方根）时，平方和溢出为Inf，此时该行`rstdOut`为0、`x1Ref`的归一化输出为0。
  - 当输入是NaN时，输出为NaN。
- 确定性计算：
  - aclnnInplaceAddRmsNorm默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_inplace_add_rms_norm.h"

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
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，资源初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); aclFinalize(); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); aclrtResetDevice(deviceId);
              aclFinalize(); return ret);

    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // check根据自己的需要处理
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> xShape = {2, 16};
    std::vector<int64_t> gammaShape = {16};
    std::vector<int64_t> rstdShape = {2, 1};
    void* x1RefDeviceAddr = nullptr;
    void* x2RefDeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;
    void* rstdDeviceAddr = nullptr;
    aclTensor* x1Ref = nullptr;
    aclTensor* x2Ref = nullptr;
    aclTensor* gamma = nullptr;
    aclTensor* rstd = nullptr;
    std::vector<float> x1RefHostData = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
                                        0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> x2RefHostData = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
                                        0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> gammaHostData = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> rstdHostData = {1, 2};
    float epsilon = 1e-6;

    // 创建x1Ref aclTensor
    ret = CreateAclTensor(x1RefHostData, xShape, &x1RefDeviceAddr, aclDataType::ACL_FLOAT, &x1Ref);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建x2Ref aclTensor
    ret = CreateAclTensor(x2RefHostData, xShape, &x2RefDeviceAddr, aclDataType::ACL_FLOAT, &x2Ref);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建gamma aclTensor
    ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT, &gamma);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建rstd aclTensor
    ret = CreateAclTensor(rstdHostData, rstdShape, &rstdDeviceAddr, aclDataType::ACL_FLOAT, &rstd);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 3. 调用CANN算子库API，需要修改为具体的API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnInplaceAddRmsNorm第一段接口
    ret = aclnnInplaceAddRmsNormGetWorkspaceSize(x1Ref, x2Ref, gamma, epsilon, rstd, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInplaceAddRmsNormGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // 调用aclnnInplaceAddRmsNorm第二段接口
    ret = aclnnInplaceAddRmsNorm(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInplaceAddRmsNorm failed. ERROR: %d\n", ret); return ret);
    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    auto size = GetShapeSize(xShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), x1RefDeviceAddr,
                      size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("x1Ref result[%ld] is: %f\n", i, resultData[i]);
    }

    std::vector<float> resultData1(size, 0);
    ret = aclrtMemcpy(resultData1.data(), resultData1.size() * sizeof(resultData1[0]), x2RefDeviceAddr,
                      size * sizeof(resultData1[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("x2Ref result[%ld] is: %f\n", i, resultData1[i]);
    }

    // 参考输出比较（固定输入，示例自检）：期望x2Ref = x1 + x2；
    // x1Ref = (x1 + x2) * rstd * gamma，rstd = 1 / sqrt(mean((x1 + x2)^2) + epsilon)
    constexpr float verifyTolerance = 1e-3f;
    int64_t rows = xShape[0];
    int64_t cols = xShape[1];
    int64_t mismatch = 0;
    // 接口文档标注Atlas推理系列产品（SoC名含310P）上rstdOut不生效，此类产品跳过rstd校验
    const char* socName = aclrtGetSocName();
    bool rstdNotEffective = false;
    if (socName != nullptr) {
        rstdNotEffective = (strstr(socName, "310P") != nullptr) || (strstr(socName, "310p") != nullptr);
    }
    if (rstdNotEffective) {
        LOG_PRINT("rstdOut is not effective on this product, skip rstd verification\n");
    }
    std::vector<float> rstdResult(rows, 0);
    ret = aclrtMemcpy(rstdResult.data(), rstdResult.size() * sizeof(rstdResult[0]), rstdDeviceAddr,
                      rows * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy rstd from device to host failed. ERROR: %d\n", ret); goto cleanup);
    for (int64_t r = 0; r < rows; r++) {
        float sumSq = 0.0f;
        for (int64_t c = 0; c < cols; c++) {
            float xv = x1RefHostData[r * cols + c] + x2RefHostData[r * cols + c];
            sumSq += xv * xv;
        }
        float expectedRstd = 1.0f / std::sqrt(sumSq / static_cast<float>(cols) + epsilon);
        bool rstdMismatch = !rstdNotEffective && (!std::isfinite(rstdResult[r]) ||
                                                  std::fabs(rstdResult[r] - expectedRstd) > verifyTolerance);
        if (rstdMismatch) {
            mismatch++;
        }
        for (int64_t c = 0; c < cols; c++) {
            int64_t idx = r * cols + c;
            float expectedY = (x1RefHostData[idx] + x2RefHostData[idx]) * expectedRstd * gammaHostData[c];
            float expectedX = x1RefHostData[idx] + x2RefHostData[idx];
            if (!std::isfinite(resultData[idx]) || std::fabs(resultData[idx] - expectedY) > verifyTolerance) {
                mismatch++;
            }
            if (!std::isfinite(resultData1[idx]) || std::fabs(resultData1[idx] - expectedX) > verifyTolerance) {
                mismatch++;
            }
        }
    }
    if (mismatch > 0) {
        LOG_PRINT("output verification failed, mismatched elements: %ld\n", mismatch);
        ret = 1;
    } else {
        LOG_PRINT("output verification passed\n");
    }

    // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
cleanup:
    aclDestroyTensor(x1Ref);
    aclDestroyTensor(x2Ref);
    aclDestroyTensor(gamma);
    aclDestroyTensor(rstd);

    // 7. 释放device资源，需要根据具体API的接口定义修改
    aclrtFree(x1RefDeviceAddr);
    aclrtFree(x2RefDeviceAddr);
    aclrtFree(gammaDeviceAddr);
    aclrtFree(rstdDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ret;
}
```
