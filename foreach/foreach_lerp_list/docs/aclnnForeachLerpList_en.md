# aclnnForeachLerpList

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:56:19.633Z pushedAt=2026-11-25T07:56:35.327Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: Performs interpolation calculation on elements at corresponding positions of two tensor lists, where the tensor list weight serves as the interpolation coefficient.
- Formula:

  $$
  x1 = [{x1_0}, {x1_1}, ... {x1_{n-1}}], x2 = [{x2_0}, {x2_1}, ... {x2_{n-1}}]\\
  weight = [{weight_0}, {weight_1}, ... {weight_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  {\rm y}_i = x1_i + {\rm weight}_i × (x2_i - x1_i) (i=0,1,...n-1)
  $$

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnForeachLerpListGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation flow. Then call the "aclnnForeachLerpList" API to execute the computation.

```Cpp
aclnnStatus aclnnForeachLerpListGetWorkspaceSize(
  const aclTensorList *x1,
  const aclTensorList *x2,
  const aclTensorList *weight,
  aclTensorList       *out,
  uint64_t            *workspaceSize,
  aclOpExecutor      **executor)
```

```Cpp
aclnnStatus aclnnForeachLerpList(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnForeachLerpListGetWorkspaceSize

- **Parameters**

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
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Instruction</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Dimension (shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x1 (aclTensorList*)</td>
      <td>Input</td>
      <td>Indicates the first input tensor list used for linear interpolation computation. Corresponds to <code>x1</code> in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The data type of all tensors in this parameter must be consistent.</li><li>The shape must be consistent with the shape of the input parameters <code>x2</code> and <code>weight</code>.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x2 (aclTensorList*)</td>
      <td>Input</td>
      <td>Indicates the second input tensor list used for linear interpolation computation. Corresponds to <code>x2</code> in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The data type of all tensors in this parameter must be consistent.</li><li>The data type, data format, and shape must be consistent with the input parameter <code>x1</code>.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weight (aclTensorList*)</td>
      <td>Input</td>
      <td>Indicates the interpolation coefficient tensor list used for linear interpolation computation. Corresponds to <code>weight</code> in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The data type of all tensors in this parameter must be consistent.</li><li>The data type, data format, and shape must be consistent with the data type, data format, and shape of the input parameter <code>x1</code>.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>out (aclTensorList*)</td>
      <td>Output</td>
      <td>Indicates the output tensor list used for linear interpolation computation. Corresponds to <code>y</code> in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The data type of all tensors in this parameter must be consistent.</li><li>The data type and data format must be consistent with the data type and data format of the input parameter <code>x1</code>. The shape must be consistent with the input parameter <code>x1</code>. The storage shape size must not be less than the storage shape size of the input parameter <code>x1</code>.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, refer to [aclnn return code](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 1170px"><colgroup>
  <col style="width: 268px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
      <th>Error Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed-in x1, x2, weight, and out are null pointers.</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>The data type of x1, x2, weight, or out is not within the supported range.</td>
    </tr>
    <tr>
      <td>The data type of x1, x2, weight, or out is inconsistent (including inconsistency among tensors within each TensorList).</td>
    </tr>
    <tr>
      <td>The TensorList length of x1, x2, weight, or out is inconsistent.</td>
    </tr>
    <tr>
      <td>The shape of x1, x2, or weight is inconsistent, or the shape of out is inconsistent with x1, or the storage shape size of out is less than the storage shape size of x1.</td>
    </tr>
    <tr>
      <td>A tensor in x1, x2, weight, or out has a dimension exceeding 8.</td>
    </tr>
    <tr>
      <td>A null pointer tensor exists in the TensorList of x1, x2, weight, or out.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>An exception occurs in the internal tiling phase, for example, the TensorList length of x1, x2, weight, or out exceeds the upper limit (256).</td>
    </tr>
  </tbody></table>

## aclnnForeachLerpList

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>The workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnForeachLerpListGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the stream for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, refer to [aclnn return code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Data format: only the ND format is supported. Private formats such as FRACTAL_Z and FRACTAL_NZ are not supported. When a private format is passed in, the aclnnForeachLerpListGetWorkspaceSize API returns 161002 (ACLNN_ERR_PARAM_INVALID).
- Dimension and list length: the dimension of each tensor ranges from 0 to 8. When the dimension exceeds 8, the API returns 161002 (ACLNN_ERR_PARAM_INVALID). The upper limit of the TensorList length is 256. When the length exceeds the upper limit, 561002 (ACLNN_ERR_INNER_TILING_ERROR) is returned in the internal tiling phase.
- The shape of out must be consistent with x1, and the storage shape size must not be less than x1.
- Deterministic computation:
  - aclnnForeachLerpList defaults to a deterministic implementation.

## Example

The sample code is as follows, for reference only. For the specific compilation and execution process, refer to [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <memory>
#include <type_traits>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_foreach_lerp_list.h"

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

using StreamPtr = std::unique_ptr<std::remove_pointer<aclrtStream>::type, decltype(&aclrtDestroyStream)>;
using DeviceMemPtr = std::unique_ptr<void, decltype(&aclrtFree)>;
using TensorPtr = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using TensorListPtr = std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>;

void PrintOutResult(const std::vector<int64_t>& shape, const DeviceMemPtr& deviceAddr, const char* name)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), deviceAddr.get(),
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("%s result[%ld] is: %f\n", name, i, resultData[i]);
    }
}

int Init(int32_t deviceId, StreamPtr& stream, bool& initialized, bool& deviceSet)
{
    // Boilerplate: initialize.
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    initialized = true;
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    deviceSet = true;
    aclrtStream rawStream = nullptr;
    ret = aclrtCreateStream(&rawStream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    stream.reset(rawStream);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, aclDataType dataType,
                    DeviceMemPtr& deviceAddr, TensorPtr& tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate device-side memory.
    void* rawDeviceAddr = nullptr;
    auto ret = aclrtMalloc(&rawDeviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    deviceAddr.reset(rawDeviceAddr);
    // Call aclrtMemcpy to copy host-side data to the device-side memory.
    ret = aclrtMemcpy(deviceAddr.get(), size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of the contiguous tensors.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create an aclTensor.
    aclTensor* rawTensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                                           aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddr.get());
    CHECK_RET(rawTensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
    tensor.reset(rawTensor);
    return 0;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream. Refer to the acl API manual.
    // Fill in deviceId based on your actual device.
    int32_t deviceId = 0;
    bool initialized = false;
    bool deviceSet = false;
    std::shared_ptr<void> aclGuard(nullptr, [&](void*) {
        if (deviceSet) {
            aclrtResetDevice(deviceId);
        }
        if (initialized) {
            aclFinalize();
        }
    });
    StreamPtr stream(nullptr, &aclrtDestroyStream);
    auto ret = Init(deviceId, stream, initialized, deviceSet);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Construct the input and output. Customize the construction based on the API definition.
    std::vector<int64_t> selfShape1 = {2, 3};
    std::vector<int64_t> selfShape2 = {1, 3};
    std::vector<int64_t> otherShape1 = {2, 3};
    std::vector<int64_t> otherShape2 = {1, 3};
    std::vector<int64_t> weightShape1 = {2, 3};
    std::vector<int64_t> weightShape2 = {1, 3};
    std::vector<int64_t> outShape1 = {2, 3};
    std::vector<int64_t> outShape2 = {1, 3};
    std::vector<float> input1HostData = {1, 2, 3, 4, 5, 6};
    std::vector<float> input2HostData = {7, 8, 9};
    std::vector<float> other1HostData = {1, 2, 3, 4, 5, 6};
    std::vector<float> other2HostData = {7, 8, 9};
    std::vector<float> weight1HostData = {1, 2, 3, 4, 5, 6};
    std::vector<float> weight2HostData = {7, 8, 9};
    std::vector<float> out1HostData(6, 0);
    std::vector<float> out2HostData(3, 0);

    DeviceMemPtr input1DeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr input2DeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr other1DeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr other2DeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr weight1DeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr weight2DeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr out1DeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr out2DeviceAddr(nullptr, &aclrtFree);

    TensorPtr input1(nullptr, &aclDestroyTensor);
    TensorPtr input2(nullptr, &aclDestroyTensor);
    TensorPtr other1(nullptr, &aclDestroyTensor);
    TensorPtr other2(nullptr, &aclDestroyTensor);
    TensorPtr weight1(nullptr, &aclDestroyTensor);
    TensorPtr weight2(nullptr, &aclDestroyTensor);
    TensorPtr out1(nullptr, &aclDestroyTensor);
    TensorPtr out2(nullptr, &aclDestroyTensor);

    TensorListPtr tensorListInput1(nullptr, &aclDestroyTensorList);
    TensorListPtr tensorListInput2(nullptr, &aclDestroyTensorList);
    TensorListPtr tensorListWeight(nullptr, &aclDestroyTensorList);
    TensorListPtr tensorListOutput(nullptr, &aclDestroyTensorList);

    // Create input1 aclTensor.
    ret = CreateAclTensor(input1HostData, selfShape1, aclDataType::ACL_FLOAT, input1DeviceAddr, input1);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create input1 failed. ERROR: %d\n", ret); return ret);
    // Create input2 aclTensor.
    ret = CreateAclTensor(input2HostData, selfShape2, aclDataType::ACL_FLOAT, input2DeviceAddr, input2);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create input2 failed. ERROR: %d\n", ret); return ret);
    // Create other1 aclTensor.
    ret = CreateAclTensor(other1HostData, otherShape1, aclDataType::ACL_FLOAT, other1DeviceAddr, other1);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create other1 failed. ERROR: %d\n", ret); return ret);
    // Create other2 aclTensor.
    ret = CreateAclTensor(other2HostData, otherShape2, aclDataType::ACL_FLOAT, other2DeviceAddr, other2);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create other2 failed. ERROR: %d\n", ret); return ret);
    // Create weight1 aclTensor.
    ret = CreateAclTensor(weight1HostData, weightShape1, aclDataType::ACL_FLOAT, weight1DeviceAddr, weight1);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create weight1 failed. ERROR: %d\n", ret); return ret);
    // Create weight2 aclTensor.
    ret = CreateAclTensor(weight2HostData, weightShape2, aclDataType::ACL_FLOAT, weight2DeviceAddr, weight2);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create weight2 failed. ERROR: %d\n", ret); return ret);
    // Create out1 aclTensor.
    ret = CreateAclTensor(out1HostData, outShape1, aclDataType::ACL_FLOAT, out1DeviceAddr, out1);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create out1 failed. ERROR: %d\n", ret); return ret);
    // Create out2 aclTensor.
    ret = CreateAclTensor(out2HostData, outShape2, aclDataType::ACL_FLOAT, out2DeviceAddr, out2);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create out2 failed. ERROR: %d\n", ret); return ret);

    // Create TensorList.
    std::vector<aclTensor*> tempInput1{input1.get(), input2.get()};
    tensorListInput1.reset(aclCreateTensorList(tempInput1.data(), tempInput1.size()));
    CHECK_RET(tensorListInput1 != nullptr, LOG_PRINT("aclCreateTensorList failed.\n"); return ACL_ERROR_FAILURE);
    // aclCreateTensorList takes ownership of the aclTensor. Release the local smart pointer to avoid double release.
    input1.release();
    input2.release();

    std::vector<aclTensor*> tempInput2{other1.get(), other2.get()};
    tensorListInput2.reset(aclCreateTensorList(tempInput2.data(), tempInput2.size()));
    CHECK_RET(tensorListInput2 != nullptr, LOG_PRINT("aclCreateTensorList failed.\n"); return ACL_ERROR_FAILURE);
    other1.release();
    other2.release();

    std::vector<aclTensor*> tempWeight{weight1.get(), weight2.get()};
    tensorListWeight.reset(aclCreateTensorList(tempWeight.data(), tempWeight.size()));
    CHECK_RET(tensorListWeight != nullptr, LOG_PRINT("aclCreateTensorList failed.\n"); return ACL_ERROR_FAILURE);
    weight1.release();
    weight2.release();

    std::vector<aclTensor*> tempOutput{out1.get(), out2.get()};
    tensorListOutput.reset(aclCreateTensorList(tempOutput.data(), tempOutput.size()));
    CHECK_RET(tensorListOutput != nullptr, LOG_PRINT("aclCreateTensorList failed.\n"); return ACL_ERROR_FAILURE);
    out1.release();
    out2.release();

    // 3. Call the CANN operator library API. Modify it to the specific API name.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // Call the first-phase API of aclnnForeachLerpList.
    ret = aclnnForeachLerpListGetWorkspaceSize(tensorListInput1.get(), tensorListInput2.get(), tensorListWeight.get(),
                                               tensorListOutput.get(), &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachLerpListGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // Allocate device memory based on the workspaceSize computed by the first-phase API.
    DeviceMemPtr workspaceAddr(nullptr, &aclrtFree);
    if (workspaceSize > 0) {
        void* rawWorkspaceAddr = nullptr;
        ret = aclrtMalloc(&rawWorkspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddr.reset(rawWorkspaceAddr);
    }
    // Call the second-phase API of aclnnForeachLerpList.
    ret = aclnnForeachLerpList(workspaceAddr.get(), workspaceSize, executor, stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachLerpList failed. ERROR: %d\n", ret); return ret);

    // 4. (Boilerplate) Synchronize and wait for the task execution to finish.
    ret = aclrtSynchronizeStream(stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Obtain the output value. Copy the result from the device-side memory to the host side. Modify it based on the specific API definition.
    PrintOutResult(outShape1, out1DeviceAddr, "out1");
    PrintOutResult(outShape2, out2DeviceAddr, "out2");

    return 0;
}
```
