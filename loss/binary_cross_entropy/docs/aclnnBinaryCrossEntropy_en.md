# aclnnBinaryCrossEntropy

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-22T17:07:55.970Z -->

## Applicable Products

<!-- npu="960" id8 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id8 -->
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
- <term>Atlas training products</term>: Supported
<!-- end id6 -->

## Function

- Description: Computes the binary cross entropy between self and target.

- Formula:

  $$
  \ell(self, target)= L = \{l_{1},...,l_{n}\}^{T}, \ell_{n} = - weight_{n}[target_{n}·log(self_{n}) + ((1 - target_{n})·log(1-self_{n}))]
  $$

  When reduction is not None:

  $$
  \ell(self, target)
  \begin{cases}
  mean(L), & if\ reduction = mean \\
  sum(L), & if\ reduction = sum \\
  \end{cases}
  $$

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnBinaryCrossEntropyGetWorkspaceSize" API to obtain the input parameters and calculate the required workspace size based on the process, and then call the "aclnnBinaryCrossEntropy" API to perform the computation.

```Cpp
aclnnStatus aclnnBinaryCrossEntropyGetWorkspaceSize(
  const aclTensor* self,
  const aclTensor* target,
  const aclTensor* weight,
  int64_t          reduction,
  aclTensor*       out,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnBinaryCrossEntropy(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnBinaryCrossEntropyGetWorkspaceSize

- **Parameters:**

    | <Div Style="Width:150px">Name</Div> | <Div Style="Width:120px">Input/Output</Div> | <Div Style="Width:250px">Description</Div> | <Div Style="Width:250px">Instruction</Div> | <Div Style="Width:150px">Data Type</Div> | <Div Style="Width:102px">Data Format</Div> | <Div Style="Width:102px">Dimension (Shape)</Div> | <Div Style="Width:145px">Non-Contiguous Tensor</Div> |
    | ------------------| ------------------ | --------------|-------------------- | ----------------- | --------------------- | ---------------|---------------------------|
    | self (aclTensor*) | Input | Represents the predicted probability values, i.e., the input `self` in the formula. | The value ranges from 0 to 1. Empty tensors are supported: when reduction=none, the output is an empty tensor of the same shape; when mean/sum, the output is a scalar.|  FLOAT16, FLOAT, BFLOAT16|ND|0-8 (including scalars)|√|
    | target (aclTensor*) | Input | Represents the target tensor, i.e., the input `target` in the formula. | The value ranges from 0 to 1.|  Same as `self`|ND|Same as `self`|√|
    | weight (aclTensor*) | Input | Represents the weight tensor, i.e., the input `weight` in the formula. |weight can be nullptr, which is equivalent to all weight values being 1. Weight values must be positive. |  Same as `self`|ND|Same as `self`|√|
    | reduction (int64_t) | Input | Represents the reduction method, i.e., the input `reduction` in the formula, which is an enumeration value for output reduction. | Supports 0 (none), 1 (mean), and 2 (sum). Values outside the enumeration are rejected (error code 161002). <ul><li>When set to 0, i.e., Reduction::None, no operation is performed.</li><li>When set to 1, i.e., Reduction::Mean, the average of the results is taken.</li><li>When set to 2, i.e., Reduction::Sum, the results are summed.</li></ul>| INT64 |-|-|-|
    | out (aclTensor*) | Output | Represents the computed output, i.e., $\ell(self,target)$ in the formula. | If reduction = 0, the shape is the same as `self`; otherwise, the output is a scalar (rank-0 tensor with shape ()). The output does not support alias-write or stride-0 broadcast views.|  Same as `self`|ND|0-8 (including scalars)|√|
    | workspaceSize (uint64_t*) | Output | Returns the workspace size to be applied on the Device side. | -|  -|-|-|-|
    | executor (aclOpExecutor**) | Output | Returns the op executor, which contains the operator computation flow. | -|  -|-|-|-|

    <!-- npu="910,310p" id7 -->
    - <term>Atlas inference products</term>, <term>Atlas training products</term>: The BFLOAT16 data type is not supported.

    <!-- end id7 -->

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed; width: 1244px"><colgroup>
    <col style="width: 276px">
    <col style="width: 132px">
    <col style="width: 836px">
    </colgroup>
    <thead>
      <tr>
      <th>Return Value</th>
      <th>Error Code</th>
      <th>Description</th>
      </tr></thead>
    <tbody>
      <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td> The passed-in self, target, or out is a null pointer.</td>
      </tr>
      <tr>
      <td rowspan="7">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="7">161002</td>
      <td>The data type of self, target, weight, or out is not in the supported range.</td>
      </tr>
      <tr>
      <td>The data types of self, target, weight, or out are inconsistent (they must match `self`).</td>
      </tr>
      <tr>
      <td>The out shape does not match the actual shape.</td>
      </tr>
      <tr>
      <td>The shape of target is inconsistent with the shape of self.</td>
      </tr>
      <tr>
      <td>The shape of weight is inconsistent with the shape of self (when weight is not nullptr).</td>
      </tr>
      <tr>
      <td>reduction is outside the enumeration (not within 0, 1, or 2).</td>
      </tr>
      <tr>
      <td>Dimension overflow (the output tensor has more than 8 dimensions).</td>
      </tr>
    </tbody>
    </table>

## aclnnBinaryCrossEntropy

- **Parameters:**
    <table style="undefined;table-layout: fixed; width: 1244px"><colgroup>
      <col style="width: 200px">
      <col style="width: 162px">
      <col style="width: 882px">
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
          <td>Memory address of the workspace applied by Device.</td>
        </tr>
        <tr>
          <td>workspaceSize</td>
          <td>Input</td>
          <td>Size of the workspace applied by Device, obtained by the first-phase API aclnnBinaryCrossEntropyGetWorkspaceSize.</td>
        </tr>
        <tr>
          <td>executor</td>
          <td>Input</td>
          <td>Op executor that contains the operator computation flow.</td>
        </tr>
        <tr>
          <td>stream</td>
          <td>Input</td>
          <td>Specifies the Stream for task execution.</td>
        </tr>
      </tbody>
    </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
  - aclnnBinaryCrossEntropy defaults to a deterministic implementation.

- Dynamic shape support (behavior differs by reduction):
  - When reduction="none": dynamic dimensions are supported (a dimension value of -1 in the shape indicates that the dimension is determined at run time); dynamic rank is supported (when the input has an unknown rank, the output shape is (-2,), i.e., the rank of the output tensor is determined at run time).
  - When reduction="mean" or "sum": the reduction path rejects unknown dimensions/unknown ranks at the Tiling stage (including -1 dimensions and rank -2); input shapes must be concretized to static shapes before entering the graph. The output is always a scalar (rank-0).

## Example

The following sample code is for reference only. For details about compilation and execution, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_binary_cross_entropy.h"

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

int Init(int32_t deviceId, aclrtStream* stream) {
  // Boilerplate for resource initialization.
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
  // Call aclrtMalloc to apply for memory on the Device side.
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

  // Call aclrtMemcpy to copy data from the Host side to the Device side.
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
  return 0;
}

int main() {
  // 1. (Boilerplate) Device/stream initialization. For details, see the acl API manual.
  // Fill in deviceId based on the actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  // Handle check as required.
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the inputs and outputs. Customize the construction based on the API.
  std::vector<int64_t> selfShape = {2, 2};
  std::vector<int64_t> targetShape = {2, 2};
  std::vector<int64_t> weightShape = {2, 2};
  std::vector<int64_t> outShape = {2, 2};
  void* selfDeviceAddr = nullptr;
  void* targetDeviceAddr = nullptr;
  void* weightDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  aclTensor* self = nullptr;
  aclTensor* target = nullptr;
  aclTensor* weight = nullptr;
  aclTensor* out = nullptr;
  std::vector<float> selfHostData = {0.3, 0.3, 0.3, 0.3};
  std::vector<float> targetHostData = {0.5, 0.5, 0.5, 0.5};
  std::vector<float> weightHostData = {1, 1, 1, 1};
  std::vector<float> outHostData = {0, 0, 0, 0};
  int64_t reduction = 0;
  // Create the self aclTensor.
  ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the target aclTensor.
  ret = CreateAclTensor(targetHostData, targetShape, &targetDeviceAddr, aclDataType::ACL_FLOAT, &target);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the weight aclTensor.
  ret = CreateAclTensor(weightHostData, weightShape, &weightDeviceAddr, aclDataType::ACL_FLOAT, &weight);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the out aclTensor.
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;

  // Example of calling aclnnBinaryCrossEntropy.
  // 3. Call the CANN operator library API. Replace it with the specific API name.
  // Call the first-phase API of aclnnBinaryCrossEntropy.
  ret = aclnnBinaryCrossEntropyGetWorkspaceSize(self, target, weight, reduction, out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBinaryCrossEntropyGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory based on the workspaceSize calculated by the first-phase API.
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // Call the second-phase API of aclnnBinaryCrossEntropy.
  ret = aclnnBinaryCrossEntropy(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBinaryCrossEntropy failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Wait for the task execution to complete.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value and copy the result from Device to Host. Modify it based on the specific API definition.
  auto size = GetShapeSize(outShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  // 6. Release aclTensor and aclScalar. Modify it based on the specific API definition.
  aclDestroyTensor(self);
  aclDestroyTensor(target);
  aclDestroyTensor(weight);
  aclDestroyTensor(out);

  // 7. Release device resources. Modify it according to the specific API definition.
  aclrtFree(selfDeviceAddr);
  aclrtFree(targetDeviceAddr);
  aclrtFree(weightDeviceAddr);
  aclrtFree(outDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```

In the preceding example, the shapes of self and target are both 2×2, all elements of weight are 1, and reduction is 0 (none). After the example is run, four loss values (all ranging from 0 to 1) are printed, which can be used to verify whether the computation result meets expectations.
