# aclnnFusedMatmul

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:10:52.005Z pushedAt=2026-11-25T07:56:35.427Z nl=2 -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas training products</term>: Not supported
<!-- end id7 -->

## Function

- Description: Fuses matrix multiplication with general vector computation.
- Formula:

  $$
  y = OP((x1 @ x2 + bias), x3)
  $$

  The OP type is defined by the fusedOpType input and supports the following:

  add operation:

  $$
  y=(x1 @ x2 + bias) + x3
  $$

  mul operation:

  $$
  y=(x1 @ x2 + bias) ∗ x3
  $$

  gelu_tanh operation:

  $$
  y = gelu\_tanh(x1 @ x2 + bias)
  $$

  gelu_erf operation:

  $$
  y = gelu\_erf(x1 @ x2 + bias)
  $$

  relu operation:

  $$
  y = relu(x1 @ x2 + bias)
  $$

  sigmoid operation:

  $$
  y = sigmoid(x1 @ x2 + bias) = \frac{1}{1 + \exp(-(x1 @ x2 + bias))}
  $$

  16cast32 operation:

  $$
  y = cast\_float32(x1 @ x2 + bias)
  $$

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnFusedMatmulGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that includes the operator computation flow. Then call the "aclnnFusedMatmul" API to execute the computation.

```cpp
aclnnStatus aclnnFusedMatmulGetWorkspaceSize(
  const aclTensor *x1,
  const aclTensor *x2,
  const aclTensor *bias,
  const aclTensor *x3,
  const char      *fusedOpType,
  int8_t           cubeMathType,
  const aclTensor *y,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnFusedMatmul(
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

## aclnnFusedMatmulGetWorkspaceSize

- **Parameters:**
  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
    <col style="width: 170px">
    <col style="width: 120px">
    <col style="width: 300px">
    <col style="width: 330px">
    <col style="width: 212px">
    <col style="width: 100px">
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
        <th>Dimension</th>
        <th>Non-contiguous</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>x1</td>
        <td>Input</td>
        <td>Indicates the first matrix of matrix multiplication, corresponding to x1 in the formula.</td>
        <td><li>The data type must match that of x2.</li></td>
        <td>FLOAT16, BFLOAT16, FLOAT32</td>
        <td>ND</td>
        <td>2-8 (when fusedOpType is "" or "relu"; 2-6 on other products); 2-3 (when fusedOpType is "add" or "mul"); 2 (other values)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>x2</td>
        <td>Input</td>
        <td>Indicates the second matrix of matrix multiplication, corresponding to x2 in the formula.</td>
        <td><li>The data type must match that of x1.</li></td>
        <td>The data type remains consistent with x1</td>
        <td>ND</td>
        <td>2-8 (when fusedOpType is "" or "relu"; 2-6 on other products); 2-3 (when fusedOpType is "add" or "mul"); 2 (other values)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>bias</td>
        <td>Input</td>
        <td>Indicates the bias term, corresponding to bias in the formula.</td>
        <td><li>Takes effect only when fusedOpType is "", "16cast32", "relu", "add", "mul", "gelu_erf", "gelu_tanh", or "sigmoid". The shape must be (N,) or (1, N), where N is the last dimension of the logical shape of x2. Pass a null pointer when bias is not used.</li></td>
        <td>FLOAT16, BFLOAT16, FLOAT32</td>
        <td>ND</td>
        <td>1-2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>x3</td>
        <td>Input</td>
        <td>Indicates the second matrix of the fusion operation, corresponding to x3 in the formula.</td>
        <td>Pass x3 when fusedOpType is "add" or "mul". Otherwise, you must pass a null pointer.</td>
        <td>The data type remains consistent with x1</td>
        <td>ND</td>
        <td>2-3</td>
        <td>√</td>
      </tr>
      <tr>
        <td>y</td>
        <td>Output</td>
        <td>Indicates the output matrix of the computation, corresponding to y in the formula.</td>
        <td><li>The data type must be FLOAT32 when fusedOpType is "16cast32". Otherwise, it must match that of x1.</li><li>When both x1 and x2 are nonempty, the last two dimensions of y must be (M, N), where M is the size of the second-to-last dimension of x1 and N is the size of the last dimension of x2.</li></td>
        <td>FLOAT16, BFLOAT16, FLOAT32</td>
        <td>ND</td>
        <td>2-8 (when fusedOpType is "" or "relu"; 2-6 on other products); 2-3 (when fusedOpType is "add" or "mul"); 2 (other values)</td>
        <td>√</td>
      </tr>
    <tr>
      <td>cubeMathType</td>
      <td>Input</td>
      <td>Specifies the computation logic of the Cube unit.</td>
      <td>The supported enumeration values are as follows:<ul>
        <li>0: KEEP_DTYPE, keeps the input data type for computation.</li>
        <li>1: ALLOW_FP32_DOWN_PRECISION, supports reduced-precision computation of the input data.</li>
        <li>2: USE_FP16, supports reducing the input precision to FLOAT16 for computation.</li>
        <li>3: USE_HF32, supports reducing the input precision to HFLOAT32 for computation.</li>
        <li>4: USE_FP32_ADD, supports high-precision computation.</li></ul>
      </td>
      <td>INT8</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
        <td>fusedOpType</td>
        <td>Input</td>
        <td>Indicates the fusion mode supported by the Matmul operator, corresponding to OP in the formula.</td>
        <td><li>The fusion mode value must be one of "" (indicating no fusion), "16cast32", "add", "mul", "gelu_erf", "gelu_tanh", "relu", and "sigmoid".</li></td>
        <td>STRING</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>Output</td>
        <td>Returns the workspace size that the user needs to allocate on the Device side.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>Output</td>
        <td>Returns the op executor, which includes the operator computation flow.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
  </tbody></table>

  <!-- npu="960,950" id8 -->
  - <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>:
    - cubeMathType=1: This option is not supported when the input data type is FLOAT32; no processing is performed when the input is of other data types;
    - cubeMathType=2: No processing is performed when the input data type is BFLOAT16.
    - cubeMathType=3: When the input data type is FLOAT32, it will be converted to HFLOAT32 for computation. No processing is performed when the input is of other data types.
  <!-- end id8 -->
  <!-- npu="960,950" id14 -->
  - <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>:
    - cubeMathType=4: The high-precision method is used only when all of the following conditions are met:
      - fusedOpType is "add" or "mul";
      - x1 and x2 must have the same number of dimensions, both 2D or both 3D;
      - x1, x2, and x3 must have the same data type, all BFLOAT16 or all FLOAT16.

  <!-- end id14 -->
  <!-- npu="A3,910b" id12 -->
  - <term>Atlas A2 products</term> and <term>Atlas A3 products</term>:
    - cubeMathType=0 (KEEP_DTYPE), when the input data type is FLOAT32, computation is performed in true FP32;
    - cubeMathType=1: When the input data type is FLOAT32, it is converted to HFLOAT32 for computation. When the input is of other data types, no processing is performed.
    - cubeMathType=3: When the input data type is FLOAT32, it will be converted to HFLOAT32 for computation. This option is not supported when the input is of other data types.

  <!-- end id12 -->

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:
  <table style="undefined;table-layout: fixed; width: 1030px"><colgroup>
    <col style="width: 250px">
    <col style="width: 130px">
    <col style="width: 650px">
    </colgroup>
    <thead>
      <tr>
        <th>Return Value</th>
        <th>Error Code</th>
        <th>Description</th>
      </tr></thead>
    <tbody>
      <tr>
        <td rowspan="3">ACLNN_ERR_PARAM_NULLPTR</td>
        <td rowspan="3">161001</td>
        <td>The passed-in x1, x2, and y are null pointers.</td>
      </tr>
      <tr>
        <td>When fusedOpType is add or mul, the passed-in x3 is a null pointer.</td>
      </tr>
      <tr>
        <td>x3 is not null when fusedOpType is neither "add" nor "mul".</td>
      </tr>
      <tr>
        <td rowspan="9">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="9">161002</td>
        <td>The data types of x1 and x2 differ or are not supported.</td>
      </tr>
      <tr>
        <td>The data format of x1, x2, or y is not within the supported range.</td>
      </tr>
      <tr>
        <td>The dimensions of x1, x2, or y do not meet the requirements: 2-8 dimensions are supported when fusedOpType is "" or "relu" (2-6 on other products); 2-3 dimensions are supported when fusedOpType is "add" or "mul"; two dimensions, or three dimensions with a batch axis of 1, are supported when fusedOpType is "16cast32"; two dimensions are supported for other values.</td>
      </tr>
      <tr>
        <td>When fusedOpType is "add" or "mul", the shape of x3 does not meet the requirements: when x3 is two-dimensional, Shape[-2] and Shape[-1] need to remain consistent with Shape[-2] and Shape[-1] of y; when x3 is three-dimensional, Shape[-2] and Shape[-1] need to remain consistent with Shape[-2] and Shape[-1] of y, and the batch axis needs to be consistent with y or be 1.</td>
      </tr>
      <tr>
        <td>The passed-in fusedOpType is not one of "", "16cast32", "add", "mul", "gelu_tanh", "gelu_erf", "relu", and "sigmoid".</td>
      </tr>
      <tr>
        <td>Both x1 and x2 are nonempty, but the last two dimensions of y do not match (M, N) of the matrix product.</td>
      </tr>
      <tr>
        <td>The shape of bias is not (N,) or (1, N), where N is the last dimension of the logical shape of x2.</td>
      </tr>
      <tr>
        <td>Bias is provided when K is 0, or x1 or x2 is empty when fusedOpType is "16cast32" or "sigmoid".</td>
      </tr>
      <tr>
        <td>When the passed-in fusedOpType is one of "", "add", "mul", and "relu", and the input data type is float32, cubeMathType only supports 3.</td>
      </tr>
  </tbody></table>

## aclnnFusedMatmul

- **Parameters:**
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
        <td>Workspace memory address allocated on the Device side.</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>Input</td>
        <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnFusedMatmulGetWorkspaceSize.</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>Input</td>
        <td>Op executor, which includes the operator computation flow.</td>
      </tr>
      <tr>
        <td>stream</td>
        <td>Input</td>
        <td>Specifies the Stream for executing the task.</td>
      </tr>
  </tbody></table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- All fusion modes that support bias require the shape of bias to be (N,) or (1, N), where N is the last dimension of the logical shape of x2. The data type of bias must be consistent with the matrix input or be FLOAT32. When bias is passed in, the K axis of matrix multiplication must be greater than 0.
- For GELU (gelu_erf, gelu_tanh) and Sigmoid (sigmoid), the computation order is to first perform matrix multiplication and add bias, then perform element-wise activation. When bias is not passed in, no bias is added.
<!-- npu="960,950" id15 -->
- When fusedOpType is "sigmoid", only <term>Ascend 960DT products</term> and <term>Ascend 950PR&950DT products</term> are supported. x1, x2, and y must be two-dimensional, and the data type must be FLOAT16 for all or BFLOAT16 for all. The shape of x1 is (M, K), the shape of x2 is (K, N), and the shape of y is (M, N). M, N, and K must all be greater than 0. x3 must be a null pointer.
<!-- end id15 -->
<!-- npu="960,950" id16 -->
- When fusedOpType is "add" or "mul", only <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term> are supported.
<!-- end id16 -->
<!-- npu="A3,910b" id13 -->
- <term>Atlas A2 products</term> and <term>Atlas A3 products</term> only support fusedOpType "relu". The input and output are ND, and the data type of x1/x2/y is FLOAT16, BFLOAT16, or FLOAT32. FLOAT32 supports cubeMathType=KEEP_DTYPE (true FP32) and cubeMathType=3 (HF32). The formula is y = relu(x1 @ x2 + bias). Two-dimensional uses MatMulV3, and three to six dimensions with consistent batch dimensions use BatchMatMulV3. The relu shared-x2 batch axis merging scenario on <term>Atlas A2 products</term> and <term>Atlas A3 products</term> is not supported.
<!-- end id13 -->

- Determinism description:

  <!-- npu="960,950" id9 -->
  - <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>: aclnnFusedMatmul defaults to a deterministic implementation.
  <!-- end id9 -->
  <!-- npu="A3" id10 -->
  - <term>Atlas A3 products</term>: defaults to a deterministic implementation when fusedOpType is relu.
  <!-- end id10 -->
  <!-- npu="910b" id11 -->
  - <term>Atlas A2 products</term>: defaults to a deterministic implementation when fusedOpType is relu.
  <!-- end id11 -->

- When fusedOpType is "gelu_erf" or "gelu_tanh", the data types of x1 and x2 must be BFLOAT16 or FLOAT16, and only 2D x1, x2, and y are supported. When fusedOpType is "" or "relu", the data types of x1 and x2 must be FLOAT32 (only cubeMathType 3 is supported), BFLOAT16, or FLOAT16. When fusedOpType is "16cast32", the data types of x1 and x2 must be BFLOAT16 or FLOAT16, and 2D x1, x2, and y, or 3D tensors with a batch axis of 1, are supported. When fusedOpType is "add" or "mul", the data types of x1, x2, and x3 must be FLOAT32 (only cubeMathType 3 is supported), BFLOAT16, or FLOAT16.
- When fusedOpType is "", "relu", "add", or "mul", batch axis broadcast is not supported in multi-dimensional scenarios, and the batch dimensions need to be consistent. The following relu shared-x2 scenario is an exception.
- If a leading batch axis of x1, x2, or x3 is produced by expand (the axis has stride 0 and a length greater than 1, that is, single-batch data expanded to multiple batches), the underlying implementation does not support this broadcast, while the aclnn API converts the input into a contiguous tensor through Contiguous before computation. When the batch count or matrix dimensions are large, this materialization takes extra memory and may cause OOM. Ensure that the data of each batch axis is stored independently.
<!-- npu="960,950" id17 -->
- <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>: When fusedOpType is "relu", the scenario where x1 is 3-8 dimensional, x1 is not transposed, and all batch axes of x2 are 1 (including x2 being two-dimensional) is supported. In this case, the number of dimensions of x1 and x2 can differ, and the output shape is determined by the MatMul batch axis broadcast rule. The product of all batch axes of x1 and the M axis length must not exceed INT32_MAX.
<!-- end id17 -->
- When fusedOpType is "add" or "mul", in the BMM (3-dimensional) use case, x1, x2, and y support 3 dimensions. x3 supports 2-3 dimensions. A 2-dimensional x3 can be broadcast as a matrix for a 3-dimensional output. For a 3-dimensional x3, its batch axis must be the same as that of y or be 1.
- When fusedOpType is "16cast32", the data type of the output y must be FLOAT32.
- When x1 or x2 is an empty Tensor, fusedOpType values "", "relu", "gelu_erf", "gelu_tanh", "add", and "mul" are supported, while "16cast32" and "sigmoid" are not supported. When K is 0, bias must be a null pointer.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_fused_matmul.h"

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
  // Call aclrtMalloc to allocate device-side memory.
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // Call aclrtMemcpy to copy host-side data to device-side memory.
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Compute the strides of the contiguous tensor.
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call the aclCreateTensor API to create aclTensor.
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
  // Fill in deviceId according to your actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the input and output. Customize the construction according to the API.
  std::vector<int64_t> xShape = {16, 32};
  std::vector<int64_t> x2Shape = {32, 16};
  std::vector<int64_t> x3Shape = {16, 16};
  std::vector<int64_t> yShape = {16, 16};
  void* xDeviceAddr = nullptr;
  void* x2DeviceAddr = nullptr;
  void* x3DeviceAddr = nullptr;
  void* yDeviceAddr = nullptr;
  aclTensor* x = nullptr;
  aclTensor* x2 = nullptr;
  aclTensor* x3 = nullptr;
  aclTensor* y = nullptr;
  std::vector<float> xHostData(512, 1);
  std::vector<float> x2HostData(512, 1);
  std::vector<float> x3HostData(256, 1);
  std::vector<float> yHostData(256, 0);
  // Create the x aclTensor.
  ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the x2 aclTensor.
  ret = CreateAclTensor(x2HostData, x2Shape, &x2DeviceAddr, aclDataType::ACL_FLOAT16, &x2);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the x3 aclTensor.
  ret = CreateAclTensor(x3HostData, x3Shape, &x3DeviceAddr, aclDataType::ACL_FLOAT16, &x3);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // Create the y aclTensor.
  ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT16, &y);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. Call the CANN operator library API. Modify it to the specific API name.
  int8_t cubeMathType = 0;
  const char* fusedOpType = "add";
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  // Call the first-phase API of aclnnFusedMatmul.
  ret = aclnnFusedMatmulGetWorkspaceSize(x, x2, nullptr, x3, fusedOpType, cubeMathType, y, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFusedMatmulGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory according to the workspaceSize computed by the first-phase API.
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // Call the second-phase API of aclnnFusedMatmul.
  ret = aclnnFusedMatmul(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFusedMatmul failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronously wait for the task to finish.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value and copy the result from device-side memory to the host side. Modify it according to the specific API definition.
  auto size = GetShapeSize(yShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), yDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  // 6. Release aclTensor and aclScalar. Modify it according to the specific API definition.
  aclDestroyTensor(x);
  aclDestroyTensor(x2);
  aclDestroyTensor(x3);
  aclDestroyTensor(y);

  // 7. Release device resources. Modify it according to the specific API definition.
  aclrtFree(xDeviceAddr);
  aclrtFree(x2DeviceAddr);
  aclrtFree(x3DeviceAddr);
  aclrtFree(yDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
