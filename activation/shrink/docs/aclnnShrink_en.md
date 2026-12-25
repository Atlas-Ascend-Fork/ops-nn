# aclnnShrink

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:41:12.351Z pushedAt=2026-11-25T07:56:35.165Z nl=2 -->

## Applicable Products

<!-- npu="960" id96 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id96 -->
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
- <term>Atlas inference products</term>: Supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: Performs a nonlinear transformation on the input tensor. Based on the relationship between the input value self and the threshold lambd, the input is scaled and shifted using the offset bias.

- Formula:

  $$
  out=\begin{cases}
  self-bias,  self > lambd \\
  self+bias,  self < -lambd \\
  0,  -lambd ≤self ≤lambd\\
  \end{cases}
  $$

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnShrinkGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that includes the operator computation flow, and then call the "aclnnShrink" API to execute the computation.

```Cpp
aclnnStatus aclnnShrinkGetWorkspaceSize(
  const aclTensor* self,
  const aclScalar* lambd,
  const aclScalar* bias,
  aclTensor*       out,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnShrink(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

## aclnnShrinkGetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1380px"><colgroup>
  <col style="width: 271px">
  <col style="width: 115px">
  <col style="width: 200px">
  <col style="width: 230px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 138px">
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
      <td>self (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the target tensor to be converted, which is self in the formula.</td>
      <td><ul><li>Supports null tensors.</li><li>Supports dynamic shape (-1 unknown dimension) and dynamic rank (-2) marks. In graph mode, it is passed through according to the input, and at runtime it is verified according to the final specific shape.</li><li>The total number of elements is constrained by int64 and device memory.</li><li>NaN input is output as 0 according to the dead zone (NaN is not propagated). ±inf input is processed according to the positive region/negative region respectively, and the output is the IEEE arithmetic result of x∓bias (when combined with bias=±inf, it is inf∓inf=NaN).</li></ul></td>
      <td>FLOAT, FLOAT16</td>
      <td>ND</td>
      <td>ND; supports null tensors and -1/-2 dynamic marks</td>
      <td>√</td>
    </tr>
     <tr>
      <td>lambd (aclScalar*)</td>
      <td>Input</td>
      <td>Indicates the threshold used to determine the size of self during conversion, which is lambd in the formula. The dtype must be FLOAT (non-FLOAT returns 161002). For FLOAT16 input, lambd is first converted to the input dtype (`static_cast&lt;T&gt;`) before participating in comparison, and the result near the threshold may differ from the real-number formula (for example, when x=fp16(0.5009765625) and lambd=0.5008, the real-number formula determines the positive region, while the device determines the dead zone and outputs 0). The value is a non-negative number (NaN and negative numbers including -inf return 161002, because NaN is a non-number and does not belong to the non-negative number domain). When lambd=+inf, all inputs are output as 0 according to the dead zone (including ±inf input, because the strict comparison inf>inf is false).</td>
      <td>The value is a non-negative number.</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
     <tr>
      <td>bias (aclScalar*)</td>
      <td>Input</td>
      <td>Indicates the bias value added to the target tensor during conversion, which is bias in the formula. The dtype must be FLOAT (non-FLOAT returns 161002). For FLOAT16 input, bias is also first converted to the input dtype before participating in addition and subtraction. When bias=±inf, the active region is calculated according to IEEE arithmetic: finite input outputs the corresponding ±inf, and ±inf input outputs NaN when it forms inf∓inf. The dead zone still outputs 0. When bias is NaN, 161002 is returned (NaN is a non-real number and does not belong to any real number domain).</td>
      <td>The value is any real number.</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
     <tr>
      <td>out (aclTensor*)</td>
      <td>Output</td>
      <td>Outputs the target tensor, which is out in the formula.</td>
      <td><ul><li>Supports null tensors.</li><li>The shape must be consistent with self.</li><li>The dtype must be consistent with self.</li><li>The format must be consistent with self (inconsistent returns 161002).</li></ul></td>
      <td>FLOAT, FLOAT16</td>
      <td>ND</td>
      <td>ND, shape consistent with self</td>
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
      <td>Returns the op executor, which includes the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 979px"><colgroup>
  <col style="width: 272px">
  <col style="width: 103px">
  <col style="width: 604px">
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
      <td>The passed self, lambd, bias, or out is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="7">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="7">161002</td>
      <td>The data type of self, lambd, or out is not within the supported range (lambd and bias only support FLOAT scalars).</td>
    </tr>
    <tr>
      <td>The shapes of self and out are inconsistent.</td>
    </tr>
    <tr>
      <td>The dtypes of self and out are inconsistent.</td>
    </tr>
    <tr>
      <td>The formats of self and out are inconsistent.</td>
    </tr>
    <tr>
      <td>self or out uses a private storage format (such as FRACTAL_NZ; this operator only supports ND).</td>
    </tr>
    <tr>
      <td>The value of lambd is a negative number.</td>
    </tr>
    <tr>
      <td>lambd or bias is NaN (NaN is a non-number and does not belong to the declared value domain).</td>
    </tr>
  </tbody></table>

## aclnnShrink

- **Parameters:**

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
      <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnShrinkGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which includes the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the stream for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
  - aclnnShrink defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <exception>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_shrink.h"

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

class AclResources {
 public:
  explicit AclResources(int32_t deviceId) : deviceId_(deviceId) {}
  AclResources(const AclResources&) = delete;
  AclResources& operator=(const AclResources&) = delete;

  ~AclResources() {
    if (stream != nullptr) {
      aclrtSynchronizeStream(stream);
    }
    if (self != nullptr) {
      aclDestroyTensor(self);
    }
    if (lambd != nullptr) {
      aclDestroyScalar(lambd);
    }
    if (bias != nullptr) {
      aclDestroyScalar(bias);
    }
    if (out != nullptr) {
      aclDestroyTensor(out);
    }
    if (selfDeviceAddr != nullptr) {
      aclrtFree(selfDeviceAddr);
    }
    if (outDeviceAddr != nullptr) {
      aclrtFree(outDeviceAddr);
    }
    if (workspaceAddr != nullptr) {
      aclrtFree(workspaceAddr);
    }
    if (stream != nullptr) {
      aclrtDestroyStream(stream);
    }
    if (deviceSelected_) {
      aclrtResetDevice(deviceId_);
    }
    if (initialized_) {
      aclFinalize();
    }
  }

  int Init() {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    initialized_ = true;
    ret = aclrtSetDevice(deviceId_);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    deviceSelected_ = true;
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return ACL_SUCCESS;
  }

  aclrtStream stream = nullptr;
  aclTensor* self = nullptr;
  aclScalar* lambd = nullptr;
  aclScalar* bias = nullptr;
  aclTensor* out = nullptr;
  void* selfDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  void* workspaceAddr = nullptr;

 private:
  int32_t deviceId_;
  bool initialized_ = false;
  bool deviceSelected_ = false;
};

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to allocate device memory.
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

  // Call aclrtMemcpy to copy host data to device memory.
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Calculate the strides of the contiguous tensor.
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call the aclCreateTensor API to create an aclTensor.
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return 1);
  return 0;
}

int main() try {
  // 1. (boilerplate) Initialize device/stream. For details, see the ACL API reference.
  // Set deviceId based on the actual device.
  int32_t deviceId = 0;
  AclResources resources(deviceId);
  auto& stream = resources.stream;
  auto ret = resources.Init();
  // Handle the check as required.
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the input and output. You need to construct them based on the API.
  std::vector<int64_t> selfShape = {4, 2};
  std::vector<int64_t> outShape = {4, 2};
  auto& selfDeviceAddr = resources.selfDeviceAddr;
  auto& outDeviceAddr = resources.outDeviceAddr;
  auto& self = resources.self;
  auto& lambd = resources.lambd;
  auto& bias = resources.bias;
  auto& out = resources.out;
  std::vector<float> selfHostData = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
  std::vector<float> outHostData = {0, 0, 0, 0, 0, 0, 0, 0};
  float lambdValue = 0.5f;
  float biasValue = 0.0;
  // Create the self aclTensor.
  ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the lambd aclTensor.
  lambd = aclCreateScalar(&lambdValue, aclDataType::ACL_FLOAT);
  CHECK_RET(lambd != nullptr, return 1);
  // Create the bias aclTensor.
  bias = aclCreateScalar(&biasValue, aclDataType::ACL_FLOAT);
  CHECK_RET(bias != nullptr, return 1);
  // Create the out aclTensor.
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. Call the CANN operator library API. Change it to the actual API name.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  // Call the first-phase API of aclnnShrink.
  ret = aclnnShrinkGetWorkspaceSize(self, lambd, bias, out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnShrinkGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Request device memory based on the workspaceSize computed by the first-phase API.
  auto& workspaceAddr = resources.workspaceAddr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // Call the second-phase API of aclnnShrink.
  ret = aclnnShrink(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnShrink failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronize and wait for the task execution to finish.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value and copy the result from device memory to host memory. Modify it based on the API definition.
  auto size = GetShapeSize(outShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  // 6. resources releases owned resources on normal return, early return, or exception.
  return 0;
} catch (const std::exception& error) {
  LOG_PRINT("Shrink sample failed: %s\n", error.what());
  return 1;
}
```
