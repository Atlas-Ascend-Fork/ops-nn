# aclnnRmsNormQuant

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:33:52.217Z pushedAt=2026-11-25T07:56:35.619Z nl=2 -->

## Applicable Products

<!-- npu="960" id19 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id19 -->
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
- <term>Atlas 200I/500 A2 inference products</term>: Supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: The RMSNorm operator is a common normalization operation in large models. Compared with the LayerNorm operator, it removes the part of subtracting the mean. The RmsNormQuant operator fuses the RMSNorm operator and the Quantize operator after RMSNorm, reducing data movement operations.
- Formula:

$$
quant\_in_i=\frac{x_i}{\operatorname{Rms}(\mathbf{x})} gamma_i + beta_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
$$

$$
y=round((quant\_in/scale)+offset)
$$

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). The "aclnnRmsNormQuantGetWorkspaceSize" API must be called first to obtain the workspace size required for computation and the executor that contains the operator computation flow. Then the "aclnnRmsNormQuant" API is called to perform computation.

```Cpp
aclnnStatus aclnnRmsNormQuantGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *gamma,
  const aclTensor *beta,
  const aclTensor *scale,
  const aclTensor *offset,
  double           epsilon,
  aclTensor       *y,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnRmsNormQuant(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnRmsNormQuantGetWorkspaceSize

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
      <td>x (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the source data tensor during the normalization process. Corresponds to `x` in the formula.</td>
      <td><ul><li>Supports null tensor.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gamma (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the weight tensor during the normalization process. Corresponds to `gamma` in the formula.</td>
      <td><ul><li>Supports null tensor.</li><li>The data type must be consistent with `x`.</li><li>If the shape is 1D, the shape must be consistent with the last dimension of `x`.</li><li>If the shape is 2D, the first dimension must be 1, and the second dimension must be consistent with the last dimension of `x`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>beta (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the offset tensor during the normalization process. Corresponds to `beta` in the formula.</td>
      <td><ul><li>Supports null tensor.</li><li>The data type must be consistent with `x`.</li><li>If the shape is 1D, the shape must be consistent with the last dimension of `x`.</li><li>If the shape is 2D, the first dimension must be 1, and the second dimension must be consistent with the last dimension of `x`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the scale tensor used to compute y during the quantization process. Corresponds to `scale` in the formula.</td>
      <td><ul><li>Supports null tensor.</li><li>The dimension is 1. For the length requirement, see the product description below.</li><li>The value of this parameter cannot be 0.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>offset (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the offset tensor used to compute y during the quantization process. Corresponds to `offset` in the formula.</td>
      <td><ul><li>Supports null tensor.</li><li>The shape must be consistent with `scale`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16, INT8, INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>epsilon (double)</td>
      <td>Input</td>
      <td>The input `epsilon` in the formula, used to prevent division by zero. The data type is DOUBLE; it is converted to FLOAT32 before device computation.</td>
      <td>A small positive number is recommended.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the final quantized output tensor. Corresponds to `y` in the formula.</td>
      <td><ul><li>Supports null tensor.</li><li>When the data type is not INT32, the shape must be consistent with the input `x`. When the data type is INT32, for the shape requirement, see Constraints.</li></ul></td>
      <td>INT32, INT8, INT4, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the device memory.</td>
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

  <!-- npu="310p,310b" id7 -->
  - <term>Atlas inference products</term>, <term>Atlas 200I/500 A2 inference products</term>: The data type of the input parameters `x`, `gamma`, `beta`, and `scale` supports only FLOAT16. The shape of `scale` is `[1]`. The data type of the output parameter `y` supports only INT8.
  <!-- end id7 -->
  <!-- npu="A3,910b" id8 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: The data type of the input parameters `x`, `gamma`, `beta`, and `scale` supports only FLOAT16 and BFLOAT16. `offset` supports only INT8. The shape of `scale` is `[1]`. The data type of the output parameter `y` supports only INT8 and INT32 (the INT4 quantization result is carried by INT32, in which case the last dimension of `y` is 1/8 of the last dimension of `x`. Directly declaring the output with the INT4 data type is not supported).
  <!-- end id8 -->

  <!-- npu="950,960" id15 -->
  - <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>: The shape of `scale` is `[1]` or `[H]`, where `H` is the size of the tail axis of `x`. The shape of `offset` is the same as `scale`. Both `gamma` and `beta` support `[H]` or `[1,H]`, and their dimension counts are not required to be the same.
  <!-- end id15 -->

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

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
      <td>If the input parameter is a mandatory input, output, or mandatory attribute and is a null pointer, 161001 is returned.</td>
    </tr>
    <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="2">161002</td>
      <td>The data type of the input or output is not within the supported range, or the data types of the input and output do not satisfy the corresponding relationship in Constraints.</td>
    </tr>
    <tr>
      <td>The shape relationship between the input and output does not meet expectations.</td>
    </tr>
  </tbody></table>

## aclnnRmsNormQuant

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
      <td>The workspace memory address allocated on the device memory.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>The workspace size allocated on the device memory, obtained by the first-phase API aclnnRmsNormQuantGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>The stream that specifies the task to be executed.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. (For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).)

## Constraints

<!-- npu="950,960,A3,910b,310p,310b" id16 -->
- <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>, <term>Atlas A3 products</term>, <term>Atlas A2 products</term>, <term>Atlas inference products</term>, <term>Atlas 200I/500 A2 inference products</term>: A null tensor is a tensor whose shape contains 0, and is not equivalent to a null pointer or a scalar. When the remaining shape and data type constraints are satisfied, both `x` and `y` can be null tensors. The first-phase API returns a 0-byte workspace, and the second-phase API does not perform computation. Mandatory parameters must still provide tensor objects.
<!-- end id16 -->

- If the value of input parameter scale or offset is NaN, or the RmsNorm computation result (corresponding to $quant\_in_i$ in the formula) is NaN, the final output of this API is 0.

<!-- npu="310p" id9 -->
- <term>Atlas inference products</term>: The length of the last dimension of x and y, and the length of the last dimension of gamma, must be greater than or equal to 32 bytes.
<!-- end id9 -->
<!-- npu="950,960" id10 -->
- <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>: When the data type of `y` is INT4, the last dimension of `x`, `gamma`, and `beta` must be an even number.
<!-- end id10 -->
<!-- npu="950,960" id11 -->
- <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>: When the data type of `y` is INT32, the last dimension of `y` must be 1/8 of the last dimension of `x`.
<!-- end id11 -->
<!-- npu="A3,910b" id18 -->
- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>: The INT4 quantization result must be declared with the INT32 data type. In this case, the last dimension of `y` must be 1/8 of the last dimension of `x`. Directly declaring the output with the INT4 data type is not supported.
<!-- end id18 -->
- Supported data types for each product model:

  <!-- npu="A3,910b" id12 -->
  - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:

    | x data type | Gamma Data Type | Beta Data Type | Scale Data Type | Offset Data Type | Epsilon Data Type | y Data Type |
    | --------- | ------------- | ------------- | ------------- | -------------- | --------- |--------- |
    | FLOAT16   | FLOAT16       | FLOAT16       | FLOAT16       | INT8           | DOUBLE      |INT8      |
    | BFLOAT16  | BFLOAT16      | BFLOAT16      | BFLOAT16      | INT8           | DOUBLE      |INT8      |
    | FLOAT16   | FLOAT16       | FLOAT16       | FLOAT16       | INT8           | DOUBLE      |INT32 (carrying INT4)      |
    | BFLOAT16  | BFLOAT16      | BFLOAT16      | BFLOAT16      | INT8           | DOUBLE      |INT32 (carrying INT4)      |
  <!-- end id12 -->

  <!-- npu="310p,310b" id13 -->
  - <term>Atlas inference products</term> and <term>Atlas 200I/500 A2 inference products</term>:

    | x data type | Gamma Data Type | Beta Data Type | Scale Data Type | Offset Data Type | Epsilon Data Type | y data type
    | --------- | ------------- | ------------- | ------------- | -------------- | --------- |--------- |
    | FLOAT16   | FLOAT16       | FLOAT16       | FLOAT16       | INT8           | DOUBLE      |INT8      |
  <!-- end id13 -->

  <!-- npu="950,960" id14 -->
  - <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>:

    | x data type | Gamma Data Type | Beta Data Type | Scale Data Type | Offset Data Type | Epsilon Data Type | y Data Type |
    | --------- | ------------- | ------------- | ------------- | -------------- | --------- |--------- |
    | FLOAT16   | FLOAT16       | FLOAT16       | FLOAT16       | INT8           | DOUBLE      |INT32, INT8, INT4, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8      |
    | BFLOAT16   | BFLOAT16       | BFLOAT16       | BFLOAT16       | INT8           | DOUBLE      |INT32, INT8, INT4, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8      |
    | FLOAT16   | FLOAT16       | FLOAT16       | FLOAT16       | FLOAT16           | DOUBLE      |INT32, INT8, INT4, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8      |
    | BFLOAT16   | BFLOAT16       | BFLOAT16       | BFLOAT16       | BFLOAT16           | DOUBLE      |INT32, INT8, INT4, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8      |
    | FLOAT32   | FLOAT32       | FLOAT32       | FLOAT32       | FLOAT32           | DOUBLE      |INT32, INT8, INT4, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8      |
    | FLOAT16   | FLOAT16       | FLOAT16       | FLOAT32       | INT32           | DOUBLE      |INT32, INT8, INT4, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8      |
    | BFLOAT16   | BFLOAT16       | BFLOAT16       | FLOAT32      | INT32           | DOUBLE      |INT32, INT8, INT4, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8      |
    | FLOAT16   | FLOAT16       | FLOAT16       | FLOAT32       | FLOAT32           | DOUBLE      |INT32, INT8, INT4, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8      |
    | BFLOAT16   | BFLOAT16       | BFLOAT16       | FLOAT32       | FLOAT32           | DOUBLE      |INT32, INT8, INT4, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8     |
  <!-- end id14 -->

- Scalar precision: `epsilon` is a DOUBLE parameter converted to FLOAT32 before device computation. On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, tiny positive values (such as 1e-46 or 1e-50) or 0.0 that underflow to 0 during conversion cause the second-phase API to return 361001; on <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>, it is used as 0 and this error is not returned.

- Deterministic computation:
  - aclnnRmsNormQuant defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_rms_norm_quant.h"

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
    // Boilerplate. Initialize resources.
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
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate device memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // Call aclrtMemcpy to copy host data to the device memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create an aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
    // Fill in deviceId based on the actual device.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // Handle check based on your needs.
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. Construct the input and output. Customize the construction based on the API definition.
    std::vector<int64_t> xShape = {3, 5};
    std::vector<int64_t> gammaShape = {1, 5};
    std::vector<int64_t> betaShape = {1, 5};
    std::vector<int64_t> scaleShape = {1};
    std::vector<int64_t> offsetShape = {1};
    std::vector<int64_t> yShape = {3, 5};
    void* xDeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;
    void* betaDeviceAddr = nullptr;
    void* scaleDeviceAddr = nullptr;
    void* offsetDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;

    aclTensor* x = nullptr;
    aclTensor* gamma = nullptr;
    aclTensor* beta = nullptr;
    aclTensor* scale = nullptr;
    aclTensor* offset = nullptr;
    aclTensor* y = nullptr;

    std::vector<aclFloat16> xHostData;
    std::vector<aclFloat16> gammaHostData;
    std::vector<aclFloat16> betaHostData;
    std::vector<aclFloat16> scaleHostData;
    float values = 0;
    for (int i = 0; i < 15; ++i) {
        values = i;
        xHostData.push_back(aclFloatToFloat16(values));
    }

    for (int i = 0; i < 5; ++i) {
        values = i;
        gammaHostData.push_back(aclFloatToFloat16(values));
        betaHostData.push_back(aclFloatToFloat16(values));
    }
    values = 1;
    scaleHostData.push_back(aclFloatToFloat16(values));

    std::vector<int8_t> offsetHostData(1, 1);
    std::vector<int8_t> yHostData(15, 0);
    double epsilon = 1e-6;
    // Create the x aclTensor.
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT16, &gamma);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(betaHostData, betaShape, &betaDeviceAddr, aclDataType::ACL_FLOAT16, &beta);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(scaleHostData, scaleShape, &scaleDeviceAddr, aclDataType::ACL_FLOAT16, &scale);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(offsetHostData, offsetShape, &offsetDeviceAddr, aclDataType::ACL_INT8, &offset);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the out aclTensor.
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_INT8, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 3. Call the CANN operator library API. Modify it to the specific API.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // Call the first-phase API of aclnnRmsNormQuant.
    ret = aclnnRmsNormQuantGetWorkspaceSize(x, gamma, beta, scale, offset, epsilon, y, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRmsNormQuantGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    // Allocate device memory based on the workspaceSize computed by the first-phase API.
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // Call the second-phase API of aclnnRmsNormQuant.
    ret = aclnnRmsNormQuant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRmsNormQuant failed. ERROR: %d\n", ret); return ret);
    // 4. (Boilerplate) Synchronize and wait for the task to finish.

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 5. Obtain the output value. Copy the result on the device memory to the host. Modify it based on the API definition of the specific API.
    auto size = GetShapeSize(yShape);
    std::vector<int8_t> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), yDeviceAddr, size * sizeof(int8_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %d\n", i, resultData[i]);
    }

    // 6. Release the aclTensor. Modify it based on the API definition of the specific API.
    aclDestroyTensor(x);
    aclDestroyTensor(gamma);
    aclDestroyTensor(beta);
    aclDestroyTensor(scale);
    aclDestroyTensor(offset);
    aclDestroyTensor(y);

    // 7. Release device resources. Modify it based on the API definition of the specific API.
    aclrtFree(xDeviceAddr);
    aclrtFree(gammaDeviceAddr);
    aclrtFree(betaDeviceAddr);
    aclrtFree(scaleDeviceAddr);
    aclrtFree(offsetDeviceAddr);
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
