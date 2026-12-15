# aclnnForeachNorm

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
- <term>Atlas推理系列产品</term>：不支持
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id7 -->

## 功能说明

- 接口功能：对输入张量列表的每个张量进行范数运算。
- 计算公式：

  <!-- npu="A3,910b" id8 -->
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：

    $$
    x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
    $$

    $$
    y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
    $$

    其中$x_i$表示输入列表中的第$i$个张量，$m_i$表示$x_i$的元素个数，$y_i$表示$x_i$对应的范数结果：

    $$
    y_i = \left(\sum_{j=0}^{m_i-1}|x_{i,j}|^{p}\right)^{\frac{1}{{p}}}
    $$
  <!-- end id8 -->

  <!-- npu="950,960" id9 -->
  - <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：

    $$
    x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
    $$

    $$
    y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
    $$

    其中$x_i$表示输入列表中的第$i$个张量，$m_i$表示$x_i$的元素个数，$y_i$表示$x_i$对应的范数结果：

    - scalar = +Inf：

      $$
      y_i = \max_{0 \le j < m_i}|x_{i,j}|
      $$

    - int(scalar) = 1：

      $$
      y_i = \sum_{j=0}^{m_i-1}|x_{i,j}|
      $$

    - other：

      $$
      y_i = \left(\sum_{j=0}^{m_i-1}|x_{i,j}|^{2}\right)^{\frac{1}{{2}}}
      $$
  <!-- end id9 -->

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnForeachNormGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnForeachNorm”接口执行计算。

```cpp
aclnnStatus aclnnForeachNormGetWorkspaceSize(
  const aclTensorList *x,
  const aclScalar     *scalar,
  const aclTensorList *out,
  uint64_t            *workspaceSize,
  aclOpExecutor      **executor)
```

```cpp
aclnnStatus aclnnForeachNorm(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnForeachNormGetWorkspaceSize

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
      <td>x（aclTensorList*）</td>
      <td>输入</td>
      <td>表示进行范数运算的输入张量列表，对应公式中的x。</td>
      <td><ul><li>支持空Tensor。</li><li>该参数中所有Tensor的数据类型保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scalar（aclScalar*）</td>
      <td>输入</td>
      <td>表示进行范数运算的阶数，对应公式中的p。</td>
      <td>-</td>
      <td>FLOAT32、DOUBLE、INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out（aclTensorList*）</td>
      <td>输出</td>
      <td>表示范数运算的输出张量列表，对应公式中的y。</td>
      <td><ul><li>该参数中Tensor的个数与入参x一致；在支持空TensorList的产品上，当x为空列表时，out也为空列表。</li><li>该参数中所有Tensor的数据类型保持一致。</li><li>每个Tensor的shape size为1，即列表中不支持空Tensor。</li><li>数据类型和数据格式与入参x的数据类型和数据格式一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>-</td>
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

  - 参数`x`、`out`的列表长度一致，最大长度均为256个。空TensorList不等同于列表内包含空Tensor，空TensorList的支持情况如下：

  <!-- npu="A3,910b" id13 -->
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：支持空TensorList，此时`x`和`out`均为空列表。
  <!-- end id13 -->

  <!-- npu="950,960" id10 -->
  - <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：不支持空TensorList，参数`x`、`out`的列表长度范围为[1, 256]。
  <!-- end id10 -->

  <!-- npu="A3,910b" id11 -->
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：
    scalar参数仅支持1和2两种取值，其他取值无法保证精度。
  <!-- end id11 -->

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
      <td>传入的x、scalar、out是空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>x、scalar、out的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>x与out的数据类型不一致。</td>
    </tr>
    <tr>
      <td>x或out的Tensor列表长度超过上限。</td>
    </tr>
    <tr>
      <td>x或out使用FRACTAL_NZ等私有存储格式；NCHW等非私有格式会规范化为ND，不做拦截。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="4">561002</td>
      <td>out的shape size不为1。</td>
    </tr>
    <tr>
      <td>x或out中的Tensor的数据类型不一致。</td>
    </tr>
    <tr>
      <td>x或out中的Tensor维度超过8维。</td>
    </tr>
    <tr>
      <td>x与out的Tensor个数不一致。</td>
    </tr>
  </tbody></table>

  <!-- npu="950,960" id12 -->
  - <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：`x`或`out`的Tensor列表长度超过256个时，返回`ACLNN_ERR_PARAM_INVALID`（161002）。
  <!-- end id12 -->

## aclnnForeachNorm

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnForeachNormGetWorkspaceSize获取。</td>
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

- 确定性计算：
  - aclnnForeachNorm默认确定性实现。

## 调用示例

示例使用input1={1,2,3,4,5,6}、input2={7,8,9}和阶数scalar=2，分别计算各Tensor的L2范数并打印out1、out2。

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_foreach_norm.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream *stream)
{
    // 固定写法，资源初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
        aclFinalize();
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return ret;
    }
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // 调用aclrtMalloc申请device侧内存
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // 调用aclrtMemcpy将host侧数据复制到device侧内存上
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

int main() {
  // 1. （固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream = nullptr;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  int exitCode = 0;
  std::vector<int64_t> selfShape1 = {2, 3};
  std::vector<int64_t> selfShape2 = {1, 3};
  std::vector<int64_t> outShape1 = {1, 1};
  std::vector<int64_t> outShape2 = {1, 1};
  void* input1DeviceAddr = nullptr;
  void* input2DeviceAddr = nullptr;
  void* out1DeviceAddr = nullptr;
  void* out2DeviceAddr = nullptr;
  void* workspaceAddr = nullptr;
  aclTensor* input1 = nullptr;
  aclTensor* input2 = nullptr;
  aclScalar* alpha = nullptr;
  aclTensor* out1 = nullptr;
  aclTensor* out2 = nullptr;
  aclTensorList* tensorListInput = nullptr;
  aclTensorList* tensorListOutput = nullptr;
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  std::vector<float> input1HostData = {1, 2, 3, 4, 5, 6};
  std::vector<float> input2HostData = {7, 8, 9};
  std::vector<float> out1HostData(1, 0);
  std::vector<float> out2HostData(1, 0);
  float alphaValue = 2;
  // 创建input1 aclTensor
  ret = CreateAclTensor(input1HostData, selfShape1, &input1DeviceAddr, aclDataType::ACL_FLOAT, &input1);
  CHECK_RET(ret == ACL_SUCCESS, exitCode = ret; goto CLEANUP);
  // 创建input2 aclTensor
  ret = CreateAclTensor(input2HostData, selfShape2, &input2DeviceAddr, aclDataType::ACL_FLOAT, &input2);
  CHECK_RET(ret == ACL_SUCCESS, exitCode = ret; goto CLEANUP);
  // 创建alpha aclScalar
  alpha = aclCreateScalar(&alphaValue, aclDataType::ACL_FLOAT);
  CHECK_RET(alpha != nullptr, exitCode = -1; goto CLEANUP);
  // 创建out1 aclTensor
  ret = CreateAclTensor(out1HostData, outShape1, &out1DeviceAddr, aclDataType::ACL_FLOAT, &out1);
  CHECK_RET(ret == ACL_SUCCESS, exitCode = ret; goto CLEANUP);
  // 创建out2 aclTensor
  ret = CreateAclTensor(out2HostData, outShape2, &out2DeviceAddr, aclDataType::ACL_FLOAT, &out2);
  CHECK_RET(ret == ACL_SUCCESS, exitCode = ret; goto CLEANUP);
  {
    std::vector<aclTensor*> tempInput{input1, input2};
    tensorListInput = aclCreateTensorList(tempInput.data(), tempInput.size());
    std::vector<aclTensor*> tempOutput{out1, out2};
    tensorListOutput = aclCreateTensorList(tempOutput.data(), tempOutput.size());
  }

  // 3. 调用CANN算子库API，需要修改为具体的API名称
  // 调用aclnnForeachNorm第一段接口
  ret = aclnnForeachNormGetWorkspaceSize(tensorListInput, alpha, tensorListOutput, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachNormGetWorkspaceSize failed. ERROR: %d\n", ret);
            exitCode = ret; goto CLEANUP);
  // 根据第一段接口计算出的workspaceSize申请device内存
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); exitCode = ret;
              goto CLEANUP);
  }
  // 调用aclnnForeachNorm第二段接口
  ret = aclnnForeachNorm(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachNorm failed. ERROR: %d\n", ret); exitCode = ret;
            goto CLEANUP);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); exitCode = ret;
            goto CLEANUP);

  // 5. 获取输出的值，将device侧内存上的结果复制至host侧，需要根据具体API的接口定义修改
  {
    auto size = GetShapeSize(outShape1);
    std::vector<float> out1Data(size, 0);
    ret = aclrtMemcpy(out1Data.data(), out1Data.size() * sizeof(out1Data[0]), out1DeviceAddr,
                      size * sizeof(out1Data[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
              exitCode = ret; goto CLEANUP);
    for (int64_t i = 0; i < size; i++) {
      LOG_PRINT("out1 result[%ld] is: %f\n", i, out1Data[i]);
    }
  }

  {
    auto size = GetShapeSize(outShape2);
    std::vector<float> out2Data(size, 0);
    ret = aclrtMemcpy(out2Data.data(), out2Data.size() * sizeof(out2Data[0]), out2DeviceAddr,
                      size * sizeof(out2Data[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
              exitCode = ret; goto CLEANUP);
    for (int64_t i = 0; i < size; i++) {
      LOG_PRINT("out2 result[%ld] is: %f\n", i, out2Data[i]);
    }
  }

CLEANUP:
  // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
  if (tensorListInput != nullptr) {
    aclDestroyTensorList(tensorListInput);
  } else {
    if (input1 != nullptr) {
      aclDestroyTensor(input1);
    }
    if (input2 != nullptr) {
      aclDestroyTensor(input2);
    }
  }
  if (tensorListOutput != nullptr) {
    aclDestroyTensorList(tensorListOutput);
  } else {
    if (out1 != nullptr) {
      aclDestroyTensor(out1);
    }
    if (out2 != nullptr) {
      aclDestroyTensor(out2);
    }
  }
  if (alpha != nullptr) {
    aclDestroyScalar(alpha);
  }

  // 7.释放device资源，需要根据具体API的接口定义修改
  if (input1DeviceAddr != nullptr) {
    aclrtFree(input1DeviceAddr);
  }
  if (input2DeviceAddr != nullptr) {
    aclrtFree(input2DeviceAddr);
  }
  if (out1DeviceAddr != nullptr) {
    aclrtFree(out1DeviceAddr);
  }
  if (out2DeviceAddr != nullptr) {
    aclrtFree(out2DeviceAddr);
  }
  if (workspaceAddr != nullptr) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return exitCode;
}
```
