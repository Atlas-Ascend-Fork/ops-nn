# aclnnL1Loss

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:08:10.952Z pushedAt=2026-11-25T07:56:35.414Z nl=2 -->

## Applicable Products

<!-- npu="960" id12 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id12 -->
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

- Description: Computes the mean absolute error (MAE) between each element of the input self and the target target. reduction specifies the reduction to apply to the output. The options are 'none', 'mean', and 'sum'. 'none' means that no reduction is applied, 'mean' means that the sum of the output is divided by the number of elements in the output, and 'sum' means that the output is summed.

- Formula:

  When `reduction` is `none`,

  $$
  \ell(x, y) = L = \{l_1,\dots,l_N\}^\top, \quad
  l_n = \left| x_n - y_n \right|,
  $$

  where $x$ is self, $y$ is target, and $N$ is the batch size. If `reduction` is not `'none'`, then

  $$
  \ell(x, y) =
  \begin{cases}
      \operatorname{mean}(L), &  \text{if reduction} = \text{'mean';}\\
      \operatorname{sum}(L),  &  \text{if reduction} = \text{'sum'.}
  \end{cases}
  $$

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnL1LossGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that includes the operator computation process, and then call the "aclnnL1Loss" API to execute the computation.

```Cpp
aclnnStatus aclnnL1LossGetWorkspaceSize(
    const aclTensor* self,
    const aclTensor* target,
    int64_t          reduction,
    aclTensor*       out,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnL1Loss(
    void            *workspace,
    uint64_t         workspaceSize,
    aclOpExecutor   *executor,
    aclrtStream      stream)
```

## aclnnL1LossGetWorkspaceSize

- **Parameters:**

  <table class="tg" style="undefined;table-layout: fixed; width: 1435px"><colgroup>
  <col style="width: 205px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 320px">
  <col style="width: 130px">
  <col style="width: 115px">
  <col style="width: 120px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th class="tg-0pky">Parameter</th>
      <th class="tg-0pky">Input/Output</th>
      <th class="tg-0pky">Description</th>
      <th class="tg-0pky">Instruction</th>
      <th class="tg-0pky">Data Type</th>
      <th class="tg-0pky">Data Format</th>
      <th class="tg-0pky">Dimension (shape)</th>
      <th class="tg-0pky">Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td class="tg-0pky">self (aclTensor*)</td>
      <td class="tg-0pky">Input</td>
      <td class="tg-0pky">The input self in the formula.</td>
      <td class="tg-0pky">The shape needs to satisfy the <a href="../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast relationship</a> with target.<br>The data type and the data type of target satisfy the data type deduction rules (see <a href="../../../docs/en/context/deduction_relationship.md" target="_blank">deduction relationship</a>).<br>Empty tensors are supported.<br>INT64 is implemented by a combination of small operators within this API.</td>
      <td class="tg-0pky">FLOAT, FLOAT16, BFLOAT16, INT64</td>
      <td class="tg-0pky">ND</td>
      <td class="tg-0pky">0-8</td>
      <td class="tg-0pky">√</td>
    </tr>
    <tr>
      <td class="tg-0pky">target (aclTensor*)</td>
      <td class="tg-0pky">Input</td>
      <td class="tg-0pky">The ground-truth label.</td>
      <td class="tg-0pky">The shape needs to satisfy the <a href="../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast relationship</a> with self.<br>The data type and self satisfy the data type deduction rules (see <a href="../../../docs/en/context/deduction_relationship.md" target="_blank">deduction relationship</a>).<br>Empty tensors are supported.<br>INT64 is implemented by a combination of small operators within this API.</td>
      <td class="tg-0pky">FLOAT, FLOAT16, BFLOAT16, INT64</td>
      <td class="tg-0pky">ND</td>
      <td class="tg-0pky">0-8</td>
      <td class="tg-0pky">√</td>
    </tr>
    <tr>
      <td class="tg-0pky">reduction (int64_t)</td>
      <td class="tg-0pky">Input</td>
      <td class="tg-0pky">Specifies the reduction to be applied to the output.</td>
      <td class="tg-0pky">Supports 0('none')|1('mean')|2('sum').<ul><li>'none' indicates that no reduction is applied</li></ul><ul><li>'mean' indicates that the sum of the output will be divided by the number of elements in the output</li></ul><ul><li>'sum' indicates that the output will be summed</li></ul></td>
      <td class="tg-0pky">INT64</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">√</td>
    </tr>
    <tr>
      <td class="tg-0pky">out (aclTensor*)</td>
      <td class="tg-0pky">Output</td>
      <td class="tg-0pky">The output tensor that stores the L1Loss computation result.</td>
      <td class="tg-0pky">The output tensor that stores the L1Loss computation result. The data type of out needs to be a data type convertible after deduction of self and target (see <a href="../../../docs/en/context/conversion_relationship.md" target="_blank">conversion relationship</a>).<br><b>Note</b>: This API validates based on the torch.can_cast semantics of PyTorch. When the deduction result of self and target is a floating-point type, out <b>must not</b> be an integer type (such as INT64); otherwise, 161002 is returned. That is, an INT64 out is available only when the deduction result is also an integer type.<br>When the value of reduction is 0, the shape of out is consistent with the shape after <a href="../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast</a> of self and target; when the value of reduction is not 0, out is a 0-dimensional tensor.<br>Empty tensor scenario (self or target contains 0 elements): when reduction is 0, out is an empty tensor; when it is 1, out is filled with NaN; when it is 2, out is filled with 0.</td>
      <td class="tg-0pky">FLOAT, FLOAT16, BFLOAT16, INT64, DOUBLE</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">0-8</td>
      <td class="tg-0pky">√</td>
    </tr>
    <tr>
      <td class="tg-0pky">workspaceSize (uint64_t*)</td>
      <td class="tg-0pky">Output</td>
      <td class="tg-0pky">Returns the workspace size to be requested on the Device side.</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
    </tr>
    <tr>
      <td class="tg-0pky">executor (aclOpExecutor**)</td>
      <td class="tg-0pky">Output</td>
      <td class="tg-0pky">Returns the op executor, which includes the operator computation process.</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
    </tr>
  </tbody></table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table class="tg" style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 269px">
  <col style="width: 120px">
  <col style="width: 761px">
  </colgroup>
  <thead>
    <tr>
      <th class="tg-0pky">Return Value</th>
      <th class="tg-0pky">Error Code</th>
      <th class="tg-0pky">Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td class="tg-0pky">ACLNN_ERR_PARAM_NULLPTR</td>
      <td class="tg-0pky">161001</td>
      <td class="tg-0pky">When the passed-in self, target, or out is a null pointer.</td>
    </tr>
    <tr>
      <td class="tg-0pky" rowspan="9">ACLNN_ERR_PARAM_INVALID</td>
      <td class="tg-0pky" rowspan="9">161002</td>
      <td class="tg-0pky">The data types of self and target do not satisfy the data type deduction rules, or the deduced dtype is not within the supported range.</td>
    </tr>
    <tr>
      <td class="tg-0pky">The data type of out is not within the supported range, or the type after data type deduction of self and target cannot be cast to the data type of out.</td>
    </tr>
    <tr>
      <td class="tg-0pky">The dimension of self or target is greater than 8.</td>
    </tr>
    <tr>
      <td class="tg-0pky">The shapes of self and target do not satisfy the <a href="../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast</a> rules.</td>
    </tr>
    <tr>
      <td class="tg-0pky">The value of reduction is not within the range 0-2.</td>
    </tr>
    <tr>
      <td class="tg-0pky">When the value of reduction is 0, the shape after <a href="../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast</a> of self and target is inconsistent with the shape of out.</td>
    </tr>
    <tr>
      <td class="tg-0pky">When the value of reduction is not 0, the dimension of out is greater than 0.</td>
    </tr>
    <tr>
      <td class="tg-0pky">When reduction is none and self is not a floating-point number, target must not be a floating-point number either.</td>
    </tr>
    <tr>
      <td class="tg-0pky">When reduction is mean, at least one of self and target is a floating-point number.</td>
    </tr>
  </tbody></table>

## aclnnL1Loss

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1151px"><colgroup>
  <col style="width: 184px">
  <col style="width: 134px">
  <col style="width: 833px">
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
      <td>The workspace memory address requested on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>The workspace size requested on the Device side, obtained by the first-phase API aclnnL1LossGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which includes the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the Stream for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
    - aclnnL1Loss defaults to a deterministic implementation.
- In LpLoss, p is the order of the loss computation. Only p=1 is supported, and the aclnn API name is aclnnL1Loss.
- dtype combination constraints for int64 input (returns `161002` when not satisfied):
    - reduction=0 (none): available when both `self` and `target` are int64; an error is reported when `self` is int64 and `target` is floating-point; available when `self` is floating-point and `target` is int64, promoted to floating-point computation.
    - reduction=1 (mean): an error is reported when both `self` and `target` are int64; available when at least one side of `self` and `target` is floating-point and the other side is int64, promoted to floating-point computation.
    - reduction=2 (sum): any combination containing int64 is available; double int64 takes the integer path, and single-side int64 is promoted to floating-point computation.

- After deduction, self and target support FLOAT, FLOAT16, INT64, and BFLOAT16 (by product, see below). INT64 is implemented by a combination of small operators within this API.

<!-- npu="950,960" id7 -->
- <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: after deduction, FLOAT, FLOAT16, BFLOAT16, and INT64 are supported.
<!-- end id7 -->
<!-- npu="A3" id8 -->
- <term>Atlas A3 products</term>: after deduction, FLOAT, FLOAT16, BFLOAT16, and INT64 are supported.
<!-- end id8 -->
<!-- npu="910b" id9 -->
- <term>Atlas A2 products</term>: after deduction, FLOAT, FLOAT16, BFLOAT16, and INT64 are supported.
<!-- end id9 -->
<!-- npu="310p" id10 -->
- <term>Atlas inference products</term>: after deduction, FLOAT, FLOAT16, and INT64 are supported, and **BFLOAT16 is not supported** (passing in BFLOAT16 returns 161002).
<!-- end id10 -->
<!-- npu="910" id11 -->
- <term>Atlas training products</term>: after deduction, FLOAT, FLOAT16, and INT64 are supported, and **BFLOAT16 is not supported** (passing in BFLOAT16 returns 161002).
<!-- end id11 -->

- Rejection obligation for data type and shape: the data type domain, data format domain, and dimension range declared in the parameter description are the complete supported range of this API. Inputs beyond the declared range (unlisted data types, dimension greater than 8, etc.) are rejected by the first-phase API and the corresponding error code is returned; callers should not rely on the behavior of undeclared combinations.

- Input/output overlap: memory overlap (aliasing) of self, target, and out is not supported. The three must be independent memory. This API does not provide in-place computation semantics, nor does it detect overlap; the behavior of passing in overlapping memory is undefined.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_l1_loss.h"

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
  // Boilerplate: initialize resources.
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
  // Call aclrtMalloc to request device-side memory.
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // Call aclrtMemcpy to copy host-side data to device-side memory.
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Compute the strides of contiguous tensors.
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call aclCreateTensor to create aclTensor.
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
  // Fill in deviceId based on the actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct input and output. Customize the construction based on the API.
  std::vector<int64_t> selfShape = {2, 2};
  std::vector<int64_t> targetShape = {2, 2};
  std::vector<int64_t> outShape = {};
  void* selfDeviceAddr = nullptr;
  void* targetDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  aclTensor* self = nullptr;
  aclTensor* target = nullptr;
  aclTensor* out = nullptr;
  std::vector<float> selfHostData = {0, 1, 2, 3};
  std::vector<float> targetHostData = {1, 1, 1, 1};
  std::vector<float> outHostData = {0};
  // Create self aclTensor.
  ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create target aclTensor.
  ret = CreateAclTensor(targetHostData, targetShape, &targetDeviceAddr, aclDataType::ACL_FLOAT, &target);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create out aclTensor.
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create reduction.
  int64_t reduction = 1;

  // 3. Call the CANN operator library API. Modify it to the specific API name.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // Call the aclnnL1Loss first-phase API.
  ret = aclnnL1LossGetWorkspaceSize(self, target, reduction, out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnL1LossGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Request device memory based on the workspaceSize computed by the first-phase API.
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // Call the aclnnL1Loss second-phase API.
  ret = aclnnL1Loss(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnL1Loss failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronously wait for the task to finish.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value and copy the result on device-side memory to the host side. Modify it based on the specific API definition.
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
  aclDestroyTensor(out);

  // 7. Release device resources. Modify it based on the specific API definition.
  aclrtFree(selfDeviceAddr);
  aclrtFree(targetDeviceAddr);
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
