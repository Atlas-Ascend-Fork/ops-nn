# aclnnGemmSyrk

## Applicable Products

<!-- npu="950" id10 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id10 -->
<!-- npu="A3" id1 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 products</term>: Not supported
<!-- end id2 -->
<!-- npu="310b" id3 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Not supported
<!-- end id5 -->

## Description

- API functions: Completes the symmetric rank-k update (syrk, referring to the cuBLAS `syrk`). Computes α times the product of A and its transpose, sums it with the product of β and C, and writes the result back to C in place (the full symmetric matrix is output, with both the upper and lower triangles written out rather than only a single triangle). The computation logic of the Cube unit can be specified through `cubeMathType`. FLOAT32 inputs support the HF32 (cubeMathType=1/3) or FP16 (cubeMathType=2) computation path.
- Computation formula (transposeX = false, a is (…, m, k) with 2 to 6 dimensions, and the preceding dimensions are batch axes):

  <div>
  C = α × (A @ A<sup>T</sup>) + β × C
  </div>

  When transposeX = true, a is stored in the transposed (…, k, m) layout, and C = α × (A<sup>T</sup> @ A) + β × C is computed (corresponding to the OP_T semantics of cublas syrk).

## Prototype

Each operator is a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the aclnnGemmSyrkGetWorkspaceSize API to obtain the workspace size required for computation and the executor that contains the operator computation process, and then call the aclnnGemmSyrk API to execute the computation.

```cpp
aclnnStatus aclnnGemmSyrkGetWorkspaceSize(
  const aclTensor *a,
  aclTensor       *cRef,
  const aclScalar *alphaOptional,
  const aclScalar *betaOptional,
  bool            transposeX,
  const char      *fillMode,
  int8_t          cubeMathType,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnGemmSyrk(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnGemmSyrkGetWorkspaceSize

- **Parameters:**
  <table style="undefined;table-layout: fixed; width: 1508px"><colgroup>
  <col style="width: 151px">
  <col style="width: 121px">
  <col style="width: 301px">
  <col style="width: 331px">
  <col style="width: 237px">
  <col style="width: 111px">
  <col style="width: 111px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Instructions</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Shape</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>a</td>
      <td>Input</td>
      <td>Input matrix of the matrix multiplication, which is A in the formula.</td>
      <td><ul><li>The data type must be the same as that of cRef (FLOAT16, BFLOAT16, or FLOAT32). See <a href="#constraints">Constraints</a>.</li>
      <li>When transposeX is true, a is stored in the transposed (…, k, m) layout (2 to 6 dimensions), where m is the last dimension of a.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>2~6</td>
      <td>√</td>
    </tr>
    <tr>
      <td>cRef</td>
      <td>Input and Output</td>
      <td>Symmetric matrix C, which is C in the formula. It is updated in place: the result is directly written back to the memory of this tensor, and the input and output are at the same address.</td>
      <td><ul><li>The shape is (…, m, m) (2 to 6 dimensions, the same as the batch axes of a). The last two dimensions are equal and equal to the m axis of a (when transposeX is true, m is the last dimension of a).</li>
      <li>The batch axes must be the same as those of a (in-place update does not support broadcasting).</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>2~6</td>
      <td>√</td>
    </tr>
    <tr>
      <td>alphaOptional(α)</td>
      <td>Input</td>
      <td>α in the formula.</td>
      <td>When it is nullptr, the default value 1.0 is used.</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>betaOptional(β)</td>
      <td>Input</td>
      <td>β in the formula.</td>
      <td>When it is nullptr, the default value 1.0 is used.</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>transposeX</td>
      <td>Input</td>
      <td>Whether to interpret a in the transposed layout.</td>
      <td>When it is true, a is stored as (k, m), and C = α × (A<sup>T</sup> @ A) + β × C is computed.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>fillMode</td>
      <td>Input</td>
      <td>Output region mode.</td>
      <td>The optional values are "full" (full symmetric matrix) / "up" (upper triangle) / "low" (lower triangle). Currently, only "full" is supported. Passing "up"/"low" returns a parameter error.</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cubeMathType</td>
      <td>Input</td>
      <td>Computation logic of the Cube unit.</td>
      <td><ul><li>The supported enumeration values are as follows:
        <ul><li>0: KEEP_DTYPE, compute with the data type of the input kept.</li>
        <li>1: ALLOW_FP32_DOWN_PRECISION, FLOAT32 input is converted to HFLOAT32 for computation. Other data types are not processed.</li>
        <li>2: USE_FP16, FLOAT32 input is converted to FLOAT16 for computation, and the result is converted back to FLOAT32 for output. Other data types are not processed.</li>
        <li>3: USE_HF32, FLOAT32 input is converted to HFLOAT32 for computation. Other data types are not processed.</li></ul></li>
        <li>When a and cRef are FLOAT32, 1/3 (HF32 mode, with the accumulator and output kept as FLOAT32) or 2 (FP16 computation, with the result converted back to FLOAT32 for output) is supported.</li>
        <li>When a and cRef are FLOAT16 or BFLOAT16, 0, 1, 2, and 3 all keep the input data type for computation (1, 2, and 3 are not processed). 0 is recommended to keep the original precision behavior.</li>
        <li>Passing a value outside [0, 3] returns a parameter error.</li></ul></td>
      <td>INT8</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Output</td>
      <td>Returns the workspace size to be requested on the Device.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **Return value:**

  aclnnStatus: the return status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API completes the input validation and reports an error in the following scenarios:
  <table style="undefined;table-layout: fixed; width: 809px"><colgroup>
  <col style="width: 257px">
  <col style="width: 121px">
  <col style="width: 431px">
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
      <td>The passed a or cRef is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="7">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="7">161002</td>
      <td>The data types and data formats of a and cRef are outside the supported range.</td>
    </tr>
    <tr>
      <td>The number of dimensions is outside [2, 6], or the numbers of dimensions of a and cRef are inconsistent.</td>
    </tr>
    <tr>
      <td>cRef is not a square matrix, or the m axis does not match that of a, or the batch axes are inconsistent with those of a.</td>
    </tr>
    <tr>
      <td>fillMode is not "full".</td>
    </tr>
    <tr>
      <td>cubeMathType is outside [0, 3].</td>
    </tr>
    <tr>
      <td>When a and cRef are FLOAT32, cubeMathType is 0 (KEEP_DTYPE).</td>
    </tr>
    <tr>
      <td>The current product is outside the supported range.</td>
    </tr>
  </tbody>
  </table>

## aclnnGemmSyrk

- **Parameters:**

  <div style="overflow-x: auto;">
  <table style="undefined;table-layout: fixed; width: 1030px"><colgroup>
  <col style="width: 250px">
  <col style="width: 130px">
  <col style="width: 650px">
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
      <td>Memory address of the workspace requested on the Device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size requested on the Device, obtained from the first-phase API aclnnGemmSyrkGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the execution task.</td>
    </tr>
  </tbody>
  </table>
  </div>

- **Return value:**

  aclnnStatus: the return status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:

  <!-- npu="950" id11 -->
  - <term>Ascend 950PR&950DT products</term>: aclnnGemmSyrk is a deterministic implementation by default (each output tile is accumulated by a single Mmad chain in a fixed order, with no atomic operations or split-K reduction).
  <!-- end id11 -->

- The value range of each dimension of m and k and the product of the multidimensional batch axes is [0, 2147483647].
- When k is 0 or alpha is 0, the API automatically routes to the element-wise computation C = β × C (`l0op::Muls`) without entering the matmul computation path. In this case, if β is 0, the output is all zeros (`l0op::ZerosLike`).
- When β is 0, the cuBLAS semantics are aligned: C is not read, and the output is α × (A @ A<sup>T</sup>).
- When the product of the m axis or the batch axes is 0, the API directly returns success without starting a kernel.
- It is recommended that input C be a symmetric matrix. When β ≠ 0, the symmetry of the output matrix depends on the symmetry of input C.
- a and cRef support FLOAT16, BFLOAT16, and FLOAT32, and both must have the same data type. FLOAT32 inputs can select the HF32 (cubeMathType=1/3, with the accumulator and output kept as FLOAT32) or FP16 (cubeMathType=2, computed in FP16 and converted back to FLOAT32 for output) path.
- cubeMathType supports only the values 0, 1, 2, and 3. Passing other values returns a parameter error. FLOAT32 inputs do not support 0. For FLOAT16 and BFLOAT16 inputs, 0 is recommended to keep the original precision behavior.

## Examples

The example code is as follows for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <cmath>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_gemm_syrk.h"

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
  // Fixed boilerplate, resource initialization
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

// Convert the uint16_t representation of FP16 to a float representation
float Fp16ToFloat(uint16_t h) {
  int s = (h >> 15) & 0x1;  // sign
  int e = (h >> 10) & 0x1F; // exponent
  int f = h & 0x3FF;        // fraction
  if (e == 0) {
    if (f == 0) {
      return s ? -0.0f : 0.0f;
    }
    float sig = f / 1024.0f;
    float result = sig * powf(2.0f, -24.0f);
    return s ? -result : result;
  } else if (e == 31) {
    return f == 0 ? (s ? -INFINITY : INFINITY) : NAN;
  }
  float result = (1.0f + f / 1024.0f) * powf(2.0f, static_cast<float>(e - 15));
  return s ? -result : result;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to request device memory
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // Call aclrtMemcpy to copy host data to the device memory
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Compute the strides of a contiguous tensor
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call the aclCreateTensor API to create an aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. (Fixed boilerplate) device/stream initialization. See the acl API manual.
  // Fill in the deviceId based on the actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the inputs and outputs. Construct them based on the API definition.
  // GemmSyrk: C = alpha * (A @ A^T) + beta * C. C is updated in place with the input and output at the same address.
  // A is (128, 64) all 1.0, and C is (128, 128) all 2.0 (symmetric). With alpha=beta=1.0, the result is 64 * 1.0 + 2.0 = 66.0.
  std::vector<int64_t> aShape = {128, 64};
  std::vector<int64_t> cShape = {128, 128};
  void* aDeviceAddr = nullptr;
  void* cDeviceAddr = nullptr;
  aclTensor* a = nullptr;
  aclTensor* cRef = nullptr;
  std::vector<uint16_t> aHostData(GetShapeSize(aShape), 0b0011110000000000); // fp16 1.0
  std::vector<uint16_t> cHostData(GetShapeSize(cShape), 0b0100000000000000); // fp16 2.0
  // Create the a aclTensor
  ret = CreateAclTensor(aHostData, aShape, &aDeviceAddr, aclDataType::ACL_FLOAT16, &a);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the cRef aclTensor (cRef is both the input and the output and is updated in place)
  ret = CreateAclTensor(cHostData, cShape, &cDeviceAddr, aclDataType::ACL_FLOAT16, &cRef);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  float alphaValue = 1.0f;
  float betaValue = 1.0f;
  // Create the alpha/beta aclScalar. When nullptr, the default value 1.0 is used.
  aclScalar* alpha = aclCreateScalar(&alphaValue, aclDataType::ACL_FLOAT);
  aclScalar* beta = aclCreateScalar(&betaValue, aclDataType::ACL_FLOAT);
  CHECK_RET(alpha != nullptr && beta != nullptr, LOG_PRINT("aclCreateScalar failed\n"); return ACL_ERROR_INTERNAL_ERROR);
  bool transposeX = false;
  const char* fillMode = "full";
  // Keep the input data type for computation. FLOAT32 inputs can pass 1/3 to enable HF32 or 2 for FP16 computation.
  int8_t cubeMathType = 0;

  // 3. Call the CANN operator library API. Change it to the specific API name.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  // Call the first-phase API of aclnnGemmSyrk
  ret = aclnnGemmSyrkGetWorkspaceSize(a, cRef, alpha, beta, transposeX, fillMode, cubeMathType, &workspaceSize,
                                      &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGemmSyrkGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Request device memory based on the workspaceSize computed by the first-phase API
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // Call the second-phase API of aclnnGemmSyrk
  ret = aclnnGemmSyrk(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGemmSyrk failed. ERROR: %d\n", ret); return ret);

  // 4. (Fixed boilerplate) Synchronously wait for the task to complete.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output values and copy the results on the device memory to the host. Modify based on the API definition.
  auto size = GetShapeSize(cShape);
  std::vector<uint16_t> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), cDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  // The expected result is all 66.0 (the sum of the products of 64 1.0 values + 2.0)
  for (int64_t i = 0; i < size; i++) {
    float diff = std::fabs(Fp16ToFloat(resultData[i]) - 66.0f);
    CHECK_RET(diff < 1e-3f, LOG_PRINT("result[%ld] is: %f, expected 66.0\n", i, Fp16ToFloat(resultData[i]));
              return ACL_ERROR_FAILURE);
  }
  LOG_PRINT("aclnnGemmSyrk in-place result check: PASS\n");

  // 6. Release the aclTensor and aclScalar. Modify based on the API definition.
  aclDestroyTensor(a);
  aclDestroyTensor(cRef);
  aclDestroyScalar(alpha);
  aclDestroyScalar(beta);

  // 7. Release the device resources. Modify based on the API definition.
  aclrtFree(aDeviceAddr);
  aclrtFree(cDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
