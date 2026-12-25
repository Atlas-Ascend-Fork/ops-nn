# aclnnForeachAddcdivScalar

## 产品支持情况

<!-- npu="960" id96 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id96 -->
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：对多个张量进行逐元素加、乘、除操作，$x2_{i}$和$x3_{i}$进行逐元素相除，并将结果乘以scalar，再与$x1_{i}$相加。

- 计算公式：

  $$
  x1 = [{x1_0}, {x1_1}, ... {x1_{n-1}}], x2 = [{x2_0}, {x2_1}, ... {x2_{n-1}}], x3 = [{x3_0}, {x3_1}, ... {x3_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  y_i = {x1}_{i}+ \frac{{x2}_{i}}{{x3}_{i}}\times{scalar} (i=0,1,...n-1)
  $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnForeachAddcdivScalarGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnForeachAddcdivScalar”接口执行计算。

```cpp
aclnnStatus aclnnForeachAddcdivScalarGetWorkspaceSize(
  const aclTensorList *x1,
  const aclTensorList *x2,
  const aclTensorList *x3,
  const aclTensor     *scalar,
  aclTensorList       *out,
  uint64_t            *workspaceSize,
  aclOpExecutor      **executor)
```

```cpp
aclnnStatus aclnnForeachAddcdivScalar(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnForeachAddcdivScalarGetWorkspaceSize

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
      <td>x1（aclTensorList*）</td>
      <td>输入</td>
      <td>表示混合运算中加法的第一个输入张量列表。对应公式中的`x1`。</td>
      <td><ul><li>支持空Tensor。</li><li>该参数中所有Tensor的数据类型保持一致。</li><li>shape与入参`x2`、`x3`的shape一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x2（aclTensorList*）</td>
      <td>输入</td>
      <td>表示混合运算中除法的第一个输入张量列表。对应公式中的`x2`。</td>
      <td><ul><li>支持空Tensor。</li><li>该参数中所有Tensor的数据类型保持一致。</li><li>数据类型、数据格式和shape与入参`x1`一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x3（aclTensorList*）</td>
      <td>输入</td>
      <td>表示混合运算中除法的第二个输入张量列表。对应公式中的`x3`。</td>
     <td><ul><li>支持空Tensor。</li><li>该参数中所有Tensor的数据类型保持一致。</li><li>数据类型、数据格式和shape与入参`x1`一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scalar（aclTensor*）</td>
      <td>输入</td>
      <td>表示混合运算中乘法的第二个输入张量。对应公式中的`scalar`。</td>
      <td><ul><li>不支持空Tensor。</li><li>元素个数为1。</li><li>数据类型与入参`x1`的数据类型具有一定对应关系：<ul><li>当`x1`的数据类型为FLOAT32、FLOAT16时，数据类型与`x1`的数据类型保持一致。</li><li>当`x1`的数据类型为BFLOAT16时，数据类型支持FLOAT32。</li></ul></li></ul></td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>out（aclTensorList*）</td>
      <td>输出</td>
      <td>表示混合运算的输出张量列表。对应公式中的`y`。</td>
      <td><ul><li>支持空Tensor。</li><li>该参数中所有Tensor的数据类型保持一致。</li><li>数据类型和数据格式与入参`x1`的数据类型和数据格式一致，shape与入参`x1`的shape一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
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
      <td>返回op执行器，包含了算子计算流程。</td>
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
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的x1、x2、x3、scalar、out是空指针。</td>
    </tr>
    <tr>
      <td rowspan="8">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="8">161002</td>
      <td>x1、x2、x3、scalar、out的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>x1、x2、x3、out的数据类型不一致。</td>
    </tr>
    <tr>
      <td>x1、x2、x3、out的shape不满足约束。</td>
    </tr>
    <tr>
      <td>x1、x2、x3或out中的Tensor的数据类型不一致。</td>
    </tr>
    <tr>
      <td>x1、x2、x3或out中的Tensor维度超过8维。</td>
    </tr>
    <tr>
      <td>scalar元素个数不为1。</td>
    </tr>
    <tr>
      <td>x1、x2、x3、scalar、out的数据格式不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>x1、x2、x3或out的Tensor列表内含空Tensor指针。</td>
    </tr>
  </tbody></table>

## aclnnForeachAddcdivScalar

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 220px">
  <col style="width: 112px">
  <col style="width: 621px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace（void*）</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t）</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，单位为字节，由第一段接口aclnnForeachAddcdivScalarGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor*）</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream（aclrtStream）</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- `x1`、`x2`、`x3`的Tensor列表长度必须一致，`out`的Tensor数量必须大于等于`x1`的Tensor数量，单个Tensor列表中Tensor的数量不超过256个。
- 确定性计算：
  - aclnnForeachAddcdivScalar默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_foreach_addcdiv_scalar.h"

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
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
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
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  // 示例中的x1_0/x1_1、x2_0/x2_1、x3_0/x3_1系列变量分别对应接口参数x1、x2、x3。
  std::vector<int64_t> x1_0Shape = {2, 3};
  std::vector<int64_t> x1_1Shape = {1, 3};
  std::vector<int64_t> x2_0Shape = {2, 3};
  std::vector<int64_t> x2_1Shape = {1, 3};
  std::vector<int64_t> x3_0Shape = {2, 3};
  std::vector<int64_t> x3_1Shape = {1, 3};
  std::vector<int64_t> outShape1 = {2, 3};
  std::vector<int64_t> outShape2 = {1, 3};
  std::vector<int64_t> scalarShape = {1};
  void* x1_0DeviceAddr = nullptr;
  void* x1_1DeviceAddr = nullptr;
  void* x2_0DeviceAddr = nullptr;
  void* x2_1DeviceAddr = nullptr;
  void* x3_0DeviceAddr = nullptr;
  void* x3_1DeviceAddr = nullptr;
  void* out1DeviceAddr = nullptr;
  void* out2DeviceAddr = nullptr;
  void* scalarDeviceAddr = nullptr;
  aclTensor* x1_0 = nullptr;
  aclTensor* x1_1 = nullptr;
  aclTensor* x2_0 = nullptr;
  aclTensor* x2_1 = nullptr;
  aclTensor* x3_0 = nullptr;
  aclTensor* x3_1 = nullptr;
  aclTensor* scalar = nullptr;
  aclTensor* out1 = nullptr;
  aclTensor* out2 = nullptr;
  std::vector<float> x1_0HostData = {1, 2, 3, 4, 5, 6};
  std::vector<float> x1_1HostData = {7, 8, 9};
  std::vector<float> x2_0HostData = {1, 2, 3, 4, 5, 6};
  std::vector<float> x2_1HostData = {7, 8, 9};
  std::vector<float> x3_0HostData = {1, 2, 3, 4, 5, 6};
  std::vector<float> x3_1HostData = {7, 8, 9};
  std::vector<float> out1HostData(6, 0);
  std::vector<float> out2HostData(3, 0);
  std::vector<float> scalarValueHostData = {1.2f};
  aclTensorList* tensorListX1 = nullptr;
  aclTensorList* tensorListX2 = nullptr;
  aclTensorList* tensorListX3 = nullptr;
  aclTensorList* tensorListOutput = nullptr;
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  void* workspaceAddr = nullptr;
  std::vector<aclTensor*> tempX1;
  std::vector<aclTensor*> tempX2;
  std::vector<aclTensor*> tempX3;
  std::vector<aclTensor*> tempOutput;
  int64_t size = 0;
  std::vector<float> out1Data;
  std::vector<float> out2Data;

  // 创建x1_0 aclTensor
  ret = CreateAclTensor(x1_0HostData, x1_0Shape, &x1_0DeviceAddr, aclDataType::ACL_FLOAT, &x1_0);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // 创建x1_1 aclTensor
  ret = CreateAclTensor(x1_1HostData, x1_1Shape, &x1_1DeviceAddr, aclDataType::ACL_FLOAT, &x1_1);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // 创建x2_0 aclTensor
  ret = CreateAclTensor(x2_0HostData, x2_0Shape, &x2_0DeviceAddr, aclDataType::ACL_FLOAT, &x2_0);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // 创建x2_1 aclTensor
  ret = CreateAclTensor(x2_1HostData, x2_1Shape, &x2_1DeviceAddr, aclDataType::ACL_FLOAT, &x2_1);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // 创建x3_0 aclTensor
  ret = CreateAclTensor(x3_0HostData, x3_0Shape, &x3_0DeviceAddr, aclDataType::ACL_FLOAT, &x3_0);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // 创建x3_1 aclTensor
  ret = CreateAclTensor(x3_1HostData, x3_1Shape, &x3_1DeviceAddr, aclDataType::ACL_FLOAT, &x3_1);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // 创建scalar aclTensor
  ret = CreateAclTensor(scalarValueHostData, scalarShape, &scalarDeviceAddr, aclDataType::ACL_FLOAT, &scalar);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // 创建out1 aclTensor
  ret = CreateAclTensor(out1HostData, outShape1, &out1DeviceAddr, aclDataType::ACL_FLOAT, &out1);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // 创建out2 aclTensor
  ret = CreateAclTensor(out2HostData, outShape2, &out2DeviceAddr, aclDataType::ACL_FLOAT, &out2);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);

  tempX1 = {x1_0, x1_1};
  tensorListX1 = aclCreateTensorList(tempX1.data(), tempX1.size());
  tempX2 = {x2_0, x2_1};
  tensorListX2 = aclCreateTensorList(tempX2.data(), tempX2.size());
  tempX3 = {x3_0, x3_1};
  tensorListX3 = aclCreateTensorList(tempX3.data(), tempX3.size());
  tempOutput = {out1, out2};
  tensorListOutput = aclCreateTensorList(tempOutput.data(), tempOutput.size());

  // 3. 调用CANN算子库API，需要修改为具体的API名称
  // 调用aclnnForeachAddcdivScalar第一段接口
  ret = aclnnForeachAddcdivScalarGetWorkspaceSize(tensorListX1, tensorListX2, tensorListX3, scalar, tensorListOutput, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachAddcdivScalarGetWorkspaceSize failed. ERROR: %d\n", ret); goto cleanup);
  // 根据第一段接口计算出的workspaceSize申请device内存
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); goto cleanup);
  }
  // 调用aclnnForeachAddcdivScalar第二段接口
  ret = aclnnForeachAddcdivScalar(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachAddcdivScalar failed. ERROR: %d\n", ret); goto cleanup);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); goto cleanup);

  // 5. 获取输出的值，将device侧内存上的结果复制至host侧，需要根据具体API的接口定义修改
  size = GetShapeSize(outShape1);
  out1Data.resize(size, 0);
  ret = aclrtMemcpy(out1Data.data(), out1Data.size() * sizeof(out1Data[0]), out1DeviceAddr,
                    size * sizeof(out1Data[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); goto cleanup);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("out1 result[%ld] is: %f\n", i, out1Data[i]);
  }

  size = GetShapeSize(outShape2);
  out2Data.resize(size, 0);
  ret = aclrtMemcpy(out2Data.data(), out2Data.size() * sizeof(out2Data[0]), out2DeviceAddr,
                    size * sizeof(out2Data[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); goto cleanup);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("out2 result[%ld] is: %f\n", i, out2Data[i]);
  }

cleanup:
  // 6. 释放aclTensor，需要根据具体API的接口定义修改
  if (tensorListX1 != nullptr) {
    aclDestroyTensorList(tensorListX1);
  } else {
    if (x1_0 != nullptr) {
      aclDestroyTensor(x1_0);
    }
    if (x1_1 != nullptr) {
      aclDestroyTensor(x1_1);
    }
  }
  if (tensorListX2 != nullptr) {
    aclDestroyTensorList(tensorListX2);
  } else {
    if (x2_0 != nullptr) {
      aclDestroyTensor(x2_0);
    }
    if (x2_1 != nullptr) {
      aclDestroyTensor(x2_1);
    }
  }
  if (tensorListX3 != nullptr) {
    aclDestroyTensorList(tensorListX3);
  } else {
    if (x3_0 != nullptr) {
      aclDestroyTensor(x3_0);
    }
    if (x3_1 != nullptr) {
      aclDestroyTensor(x3_1);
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
  if (scalar != nullptr) {
    aclDestroyTensor(scalar);
  }

  // 7.释放device资源，需要根据具体API的接口定义修改
  if (x1_0DeviceAddr != nullptr) {
    aclrtFree(x1_0DeviceAddr);
  }
  if (x1_1DeviceAddr != nullptr) {
    aclrtFree(x1_1DeviceAddr);
  }
  if (x2_0DeviceAddr != nullptr) {
    aclrtFree(x2_0DeviceAddr);
  }
  if (x2_1DeviceAddr != nullptr) {
    aclrtFree(x2_1DeviceAddr);
  }
  if (x3_0DeviceAddr != nullptr) {
    aclrtFree(x3_0DeviceAddr);
  }
  if (x3_1DeviceAddr != nullptr) {
    aclrtFree(x3_1DeviceAddr);
  }
  if (out1DeviceAddr != nullptr) {
    aclrtFree(out1DeviceAddr);
  }
  if (out2DeviceAddr != nullptr) {
    aclrtFree(out2DeviceAddr);
  }
  if (scalarDeviceAddr != nullptr) {
    aclrtFree(scalarDeviceAddr);
  }
  if (workspaceAddr != nullptr) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return ret;
}
```
