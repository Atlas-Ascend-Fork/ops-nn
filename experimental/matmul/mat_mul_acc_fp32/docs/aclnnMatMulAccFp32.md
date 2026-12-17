# aclnnMatMulAccFp32

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：不支持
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

- 接口功能：fp16 输入、**fp32 累加器输出**的矩阵乘。区别于常规 MatMul（输出 dtype 与输入一致，fp16 入即 fp16 出），本接口直接输出 fp32 累加结果，使下游 epilogue（激活、反量化、残差相加）可在 fp32 上链式计算，仅在最终一次舍入，避免二次舍入带来的精度损失。

- 计算公式：

$$
acc[M, N] = a[M, K] \times b[K, N]
$$

## 函数原型

每个算子分为[两段式接口](../../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnMatMulAccFp32GetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnMatMulAccFp32”接口执行计算。

```Cpp
aclnnStatus aclnnMatMulAccFp32GetWorkspaceSize(
  const aclTensor *a,
  const aclTensor *b,
  aclTensor       *acc,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnMatMulAccFp32(
  void              *workspace,
  uint64_t           workspaceSize,
  aclOpExecutor     *executor,
  const aclrtStream  stream)
```

## aclnnMatMulAccFp32GetWorkspaceSize

- **参数说明：**

  | 参数名        | 输入/输出 | 描述                                    | 使用说明                                | 数据类型 | 数据格式 | 维度(shape) | 非连续Tensor |
  | :------------ | :-------- | :-------------------------------------- | :-------------------------------------- | :------- | :------- | :---------- | :----------- |
  | a             | 输入      | 矩阵乘左操作数，公式中的a。             | 2维。                                   | FLOAT16  | ND       | 2           | √            |
  | b             | 输入      | 矩阵乘右操作数，公式中的b。             | 2维，b的行数须等于a的列数。             | FLOAT16  | ND       | 2           | √            |
  | acc           | 输出      | fp32 累加器，公式中的acc。              | shape为[M, N]（M=a的行数，N=b的列数）。 | FLOAT    | ND       | 2           | √            |
  | workspaceSize | 输出      | 返回需要在Device侧申请的workspace大小。 | -                                       | -        | -        | -           | -            |
  | executor      | 输出      | 返回op执行器，包含了算子计算流程。      | -                                       | -        | -        | -           | -            |

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口会完成入参校验，出现以下场景时报错：

  | 返回码                          | 错误码 | 描述                                                         |
  | :------------------------------ | -----: | :----------------------------------------------------------- |
  | ACLNN_ERR_PARAM_NULLPTR         | 161001 | 传入的a、b或acc是空指针。                                    |
  | ACLNN_ERR_PARAM_INVALID         | 161002 | 当前平台不是ascend910b/ascend910_93（NpuArch不是DAV_2201）。 |
  | ACLNN_ERR_PARAM_INVALID         | 161002 | a、b的数据类型不是FLOAT16，或acc的数据类型不是FLOAT。        |
  | ACLNN_ERR_PARAM_INVALID         | 161002 | a或b的维度不是2维。                                          |
  | ACLNN_ERR_PARAM_INVALID         | 161002 | a的列数不等于b的行数。                                       |
  | ACLNN_ERR_PARAM_INVALID         | 161002 | acc的维度不是2维。                                           |
  | ACLNN_ERR_PARAM_INVALID         | 161002 | acc的shape不是[M, N]。                                       |
  | ACLNN_ERR_INNER_CREATE_EXECUTOR | 561101 | 内部异常：创建aclOpExecutor失败。                            |
  | ACLNN_ERR_INNER_NULLPTR         | 561103 | 内部异常：contiguous、L0算子调用或ViewCopy失败。             |

## aclnnMatMulAccFp32

- **参数说明：**

  | 参数名        | 输入/输出 | 描述                                                                                |
  | :------------ | :-------- | :---------------------------------------------------------------------------------- |
  | workspace     | 输入      | 在Device侧申请的workspace内存地址。                                                 |
  | workspaceSize | 输入      | 在Device侧申请的workspace大小，由第一段接口aclnnMatMulAccFp32GetWorkspaceSize获取。 |
  | executor      | 输入      | op执行器，包含了算子计算流程。                                                      |
  | stream        | 输入      | 指定执行任务的Stream。                                                              |

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- a、b 仅支持 FLOAT16，acc 仅支持 FLOAT。
- a、b、acc 均为 2 维；a 形状 [M, K]，b 形状 [K, N]，acc 形状 [M, N]。
- 空张量语义：
  - K = 0 且 M、N > 0 时，结果为空求和，acc 会被填充为 0（返回成功）。
  - M 或 N 为 0 时 acc 本身无元素，直接返回成功，不写 acc。
- 确定性计算：
  - aclnnMatMulAccFp32 默认确定性实现（每个输出 tile 由唯一核唯一写一次）。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <cstdint>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_mat_mul_acc_fp32.h"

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

void PrintOutResult(std::vector<int64_t> &shape, void** deviceAddr) {
  auto size = GetShapeSize(shape);
  std::vector<float> resultData(size, 0);
  auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                         *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }
}

int Init(int32_t deviceId, aclrtStream* stream) {
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

// fp16 输入必须以真实半精度负载（aclFloat16 即 uint16_t）提交，不能拿 float 缓冲按 fp16 描述：
// 那样每个元素实际分配并搬了 4 字节，而张量声明 fp16（2 字节/元素），设备只把缓冲前一半字节
// 当作 fp16 载荷读取——读到的既不是原值也不是正确元素对齐，结果直接算错。
int CreateAclTensorF16(const std::vector<uint16_t>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                       aclTensor** tensor) {
  const auto size = GetShapeSize(shape) * static_cast<int64_t>(sizeof(uint16_t));
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }
  *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_FLOAT16, strides.data(), 0,
                            aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int CreateAclTensorF32(const std::vector<float>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                       aclTensor** tensor) {
  const auto size = GetShapeSize(shape) * static_cast<int64_t>(sizeof(float));
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }
  *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_FLOAT, strides.data(), 0,
                            aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // a[M, K] x b[K, N] -> acc[M, N]; 这里取 M=4, K=8, N=4。
  std::vector<int64_t> aShape = {4, 8};
  std::vector<int64_t> bShape = {8, 4};
  std::vector<int64_t> accShape = {4, 4};

  void* aDeviceAddr = nullptr;
  void* bDeviceAddr = nullptr;
  void* accDeviceAddr = nullptr;
  aclTensor* a = nullptr;
  aclTensor* b = nullptr;
  aclTensor* acc = nullptr;

  std::vector<float> aHostF32(GetShapeSize(aShape), 0.5f);
  std::vector<float> bHostF32(GetShapeSize(bShape), 0.25f);
  std::vector<float> accHostData(GetShapeSize(accShape), 0.0f);

  // fp16 输入先在 host 侧显式舍入成真实半精度负载（aclFloatToFloat16 返回 aclFloat16 == uint16_t），
  // 再按 2 字节逐元素搬到设备；不要用 float 缓冲冒充 fp16 张量。
  std::vector<uint16_t> aHostData(aHostF32.size());
  for (size_t i = 0; i < aHostF32.size(); i++) {
    aHostData[i] = aclFloatToFloat16(aHostF32[i]);
  }
  std::vector<uint16_t> bHostData(bHostF32.size());
  for (size_t i = 0; i < bHostF32.size(); i++) {
    bHostData[i] = aclFloatToFloat16(bHostF32[i]);
  }

  ret = CreateAclTensorF16(aHostData, aShape, &aDeviceAddr, &a);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensorF16(bHostData, bShape, &bDeviceAddr, &b);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensorF32(accHostData, accShape, &accDeviceAddr, &acc);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  ret = aclnnMatMulAccFp32GetWorkspaceSize(a, b, acc, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMatMulAccFp32GetWorkspaceSize failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);
  }

  ret = aclnnMatMulAccFp32(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMatMulAccFp32 failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);

  PrintOutResult(accShape, &accDeviceAddr);

  aclDestroyTensor(a);
  aclDestroyTensor(b);
  aclDestroyTensor(acc);
  aclrtFree(aDeviceAddr);
  aclrtFree(bDeviceAddr);
  aclrtFree(accDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
