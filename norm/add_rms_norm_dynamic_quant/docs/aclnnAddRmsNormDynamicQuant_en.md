# aclnnAddRmsNormDynamicQuant

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:25:46.282Z pushedAt=2026-11-25T07:56:35.554Z nl=2 -->

## Applicable Products

<!-- npu="960" id11 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id11 -->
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

- Description: The RmsNorm operator is a commonly used normalization operation in large models. Compared with the LayerNorm operator, it removes the part of subtracting the mean. The DynamicQuant operator performs symmetric dynamic quantization on the input tensor. The AddRmsNormDynamicQuant operator fuses the Add operator before RmsNorm and one or two DynamicQuant operators that receive the RmsNorm normalized output, reducing data movement in and out.
- Formula:

  $$
  x=x_{1}+x_{2}
  $$

  $$
  y = \operatorname{RmsNorm}(x)=\frac{x}{\operatorname{Rms}(\mathbf{x})}\cdot gamma, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

  - If neither smoothScale1Optional nor smoothScale2Optional is input, the outputs y2Out and scale2Out are meaningless. The computation process is as follows:

  $$
   scale1Out=row\_max(abs(y))/127
  $$

  $$
   y1Out=round(y/scale1Out)
  $$

  - If only smoothScale1Optional is input, the outputs y2Out and scale2Out are meaningless. The computation process is as follows:

  $$
    input = y\cdot smoothScale1Optional
  $$

  $$
   scale1Out=row\_max(abs(input))/127
  $$

  $$
   y1Out=round(input/scale1Out)
  $$

  - If both smoothScale1Optional and smoothScale2Optional are input, all five outputs of the operator are valid outputs. The computation process is as follows:

  $$
    input1 = y\cdot smoothScale1Optional
  $$

  $$
    input2 = y\cdot smoothScale2Optional
  $$

  $$
   scale1Out=row\_max(abs(input1))/127
  $$

  $$
   scale2Out=row\_max(abs(input2))/127
  $$

  $$
   y1Out=round(input1/scale1Out)
  $$

  $$
   y2Out=round(input2/scale2Out)
  $$

  where row_max represents the maximum value of each row.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the `aclnnAddRmsNormDynamicQuantGetWorkspaceSize` API to obtain the workspace size required for computation and the executor that includes the operator computation flow, and then call the `aclnnAddRmsNormDynamicQuant` API to execute the computation.

```Cpp
aclnnStatus aclnnAddRmsNormDynamicQuantGetWorkspaceSize(
  const aclTensor *x1,
  const aclTensor *x2,
  const aclTensor *gamma,
  const aclTensor *smoothScale1Optional,
  const aclTensor *smoothScale2Optional,
  double           epsilon,
  aclTensor       *y1Out,
  aclTensor       *y2Out,
  aclTensor       *xOut,
  aclTensor       *scale1Out,
  aclTensor       *scale2Out,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnAddRmsNormDynamicQuant(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnAddRmsNormDynamicQuantGetWorkspaceSize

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
        <th>Shape</th>
        <th>Non-contiguous Tensor</th>
      </tr></thead>
    <tbody>
    <tr>
      <td>x1 (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the source data tensor during the standardization process. Corresponds to `x1` in the formula.</td>
      <td>Empty tensors are supported.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x2 (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the source data tensor during the standardization process. Corresponds to `x2` in the formula.</td>
      <td><ul><li>Empty tensors are supported.</li><li>Shape and data type must be consistent with `x1`.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gamma (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the weight tensor during the standardization process. Corresponds to `gamma` in the formula.</td>
      <td><ul><li>Empty tensors are supported.</li><li>Data type must be consistent with `x1`.</li><li>Shape must be consistent with the last dimension of `x1`.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>smoothScale1Optional (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the smoothScale tensor used to obtain `y1Out` during quantization. Corresponds to `smoothScale1Optional` in the formula.</td>
      <td><ul><li>Empty tensors are supported.</li><li>Optional parameter. Supports passing in a null pointer.</li><li>Shape and data type must be consistent with `gamma`.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>smoothScale2Optional (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the smoothScale tensor used to obtain `y2Out` during quantization. Corresponds to `smoothScale2Optional` in the formula.</td>
      <td><ul><li>Empty tensors are supported.</li><li>Optional parameter. Supports passing in a null pointer. Must be used together with smoothScale1Optional.</li><li>Shape and data type must be consistent with `gamma`.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>epsilon (double)</td>
      <td>Input</td>
      <td>Indicates the value used to prevent division by zero. Corresponds to `epsilon` in the formula.</td>
      <td>It is recommended to pass in a small positive number, such as 1e-6. This parameter is actually carried with float32 precision. Values with an absolute value less than approximately 1.18e-38 underflow to ±0 (in which case the behavior is consistent with passing in 0.0).</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1Out (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the quantization output tensor. Corresponds to `y1Out` in the formula.</td>
      <td><ul><li>Empty tensors are supported.</li><li>Shape must be consistent with the input `x1`/`x2`.</li></ul></td>
      <td>INT8, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>y2Out (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the quantization output tensor. Corresponds to `y2Out` in the formula.</td>
      <td><ul><li>Empty tensors are supported.</li><li>When smoothScale2Optional does not exist, this output has no meaning.</li><li>If `y2Out` output has no meaning, the shape is [1]; in other scenarios, the shape must be consistent with `y1Out`.</li></ul></td>
      <td>INT8, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>xOut (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the sum of x1 and x2. Corresponds to `x` in the formula.</td>
      <td><ul><li>Empty tensors are supported.</li><li>Shape and data type must be consistent with the input `x1`/`x2`.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale1Out (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the output of the first path quantization. Corresponds to `scale1Out` in the formula.</td>
      <td><ul><li>Empty tensors are supported.</li><li>Shape must be consistent with the shape of the input `x1` after removing the last dimension, consistent with the product of `x1` after removing the last dimension, or a same-rank shape matching `x1` on all dimensions except the last with the last dimension equal to 1.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale2Out (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the output of the second path quantization. Corresponds to `scale2Out` in the formula.</td>
      <td><ul><li>Empty tensors are supported.</li><li>When smoothScale2Optional exists, the shape constraint is the same as `scale1Out`; when smoothScale2Optional does not exist, this output has no meaning (not written and shape not validated), and [1] is recommended as a placeholder.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1-8</td>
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

  <!-- npu="A3,910b" id7 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:
    - The output parameters `y1Out` and `y2Out` only support INT8.
  <!-- end id7 -->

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
      <td>If the passed-in parameter is a required input, output, or required attribute and is a null pointer, 161001 is returned.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data type of the input or output is not within the supported range, or the data type consistency requirement between parameters is not met.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>The shape of the input or output does not meet the constraint conditions, for example, the number of dimensions exceeds the supported range, or when the last dimension of `x1` is non-zero, the element count of a valid `scale1Out`/`scale2Out` output is not equal to the product of all dimensions of `x1` except the last one.</td>
    </tr>
  </tbody></table>

<!-- npu="950,960" id10 -->

- <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>: The data type of `x2`, `gamma`, non-null-pointer `smoothScale1Optional` and `smoothScale2Optional`, and `xOut` must be consistent with `x1`. Even if the data type of each parameter is within the supported range, 161002 (ACLNN_ERR_PARAM_INVALID) is still returned when this consistency constraint is not met.

<!-- end id10 -->

## aclnnAddRmsNormDynamicQuant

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
      <td>Workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnAddRmsNormDynamicQuantGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which includes the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the stream for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. (For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md))

## Constraints

- **Supported Type Description**

  Whether empty tensors are supported: empty input yields empty output.

- **Supported Data Types by Product Model**

  <!-- npu="A3,910b" id8 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:

    | `x1` data type | `x2` data type | `gamma` Data Type | `smoothScale1Optional` Data Type | `smoothScale2Optional` Data Type | `y1Out` Data Type | `y2Out` Data Type | `xOut` Data Type | `scale1Out` Data Type | `scale2Out` Data Type |
    | ----------- | ----------- | -------------- | ----------------------------- | ----------------------------- | -------------- | -------------- | ------------------ | ------------------ | ------------------ |
    | FLOAT16     | FLOAT16     | FLOAT16        | FLOAT16                       | FLOAT16                       | INT8           | INT8           | FLOAT16            | FLOAT32            | FLOAT32            |
    | BFLOAT16    | BFLOAT16    | BFLOAT16       | BFLOAT16                      | BFLOAT16                      | INT8           | INT8           | BFLOAT16            | FLOAT32            | FLOAT32            |
  <!-- end id8 -->

  <!-- npu="950,960" id9 -->
  - <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>:

    | `x1` data type | `x2` data type | `gamma` Data Type | `smoothScale1Optional` Data Type | `smoothScale2Optional` Data Type | `y1Out` Data Type | `y2Out` Data Type | `xOut` Data Type | `scale1Out` Data Type | `scale2Out` Data Type |
    | ----------- | ----------- | -------------- | ----------------------------- | ----------------------------- | -------------- | -------------- | ------------------ | ------------------ | ------------------ |
    | FLOAT16     | FLOAT16     | FLOAT16        | FLOAT16                       | FLOAT16                       | INT8           | INT8           | FLOAT16            | FLOAT32            | FLOAT32            |
    | BFLOAT16    | BFLOAT16    | BFLOAT16       | BFLOAT16                      | BFLOAT16                      | INT8           | INT8           | BFLOAT16            | FLOAT32            | FLOAT32            |
    | FLOAT16     | FLOAT16     | FLOAT16        | FLOAT16                       | FLOAT16                       | HIFLOAT8           | HIFLOAT8           | FLOAT16            | FLOAT32            | FLOAT32            |
    | BFLOAT16    | BFLOAT16    | BFLOAT16       | BFLOAT16                      | BFLOAT16                      | HIFLOAT8           | HIFLOAT8           | BFLOAT16            | FLOAT32            | FLOAT32            |
    | FLOAT16     | FLOAT16     | FLOAT16        | FLOAT16                       | FLOAT16                       | FLOAT8_E5M2           | FLOAT8_E5M2           | FLOAT16            | FLOAT32            | FLOAT32            |
    | BFLOAT16    | BFLOAT16    | BFLOAT16       | BFLOAT16                      | BFLOAT16                      | FLOAT8_E5M2           | FLOAT8_E5M2           | BFLOAT16            | FLOAT32            | FLOAT32            |
    | FLOAT16     | FLOAT16     | FLOAT16        | FLOAT16                       | FLOAT16                       | FLOAT8_E4M3FN           | FLOAT8_E4M3FN           | FLOAT16            | FLOAT32            | FLOAT32            |
    | BFLOAT16    | BFLOAT16    | BFLOAT16       | BFLOAT16                      | BFLOAT16                      | FLOAT8_E4M3FN           | FLOAT8_E4M3FN           | BFLOAT16            | FLOAT32            | FLOAT32            |
  <!-- end id9 -->

- Deterministic computation:
  - aclnnAddRmsNormDynamicQuant defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

If the installed `custom_nn` custom operator package is used, compile and run with the following command. Replace `CANN_ROOT` with the CANN installation directory and `SAMPLE` with the sample source file path. The C++ code in this document can also be saved as a `.cpp` file and used with this command.

```bash
CANN_ROOT=/path/to/cann
SAMPLE=/path/to/test_aclnn_add_rms_norm_dynamic_quant.cpp
source "$CANN_ROOT/set_env.sh"
vendor="$CANN_ROOT/vendors/custom_nn/op_api"
g++ -std=c++11 "$SAMPLE" -o add_rms_norm_dynamic_quant_example \
    -I"$vendor/include" -I"$CANN_ROOT/include" -I"$CANN_ROOT/include/aclnn" -I"$CANN_ROOT/include/aclnnop" \
    -L"$vendor/lib" -L"$CANN_ROOT/lib64" \
    -lcust_opapi -lascendcl -lnnopbase -lopapi_nn -lopapi_math
LD_LIBRARY_PATH="$vendor/lib:$CANN_ROOT/lib64:${LD_LIBRARY_PATH:-}" ./add_rms_norm_dynamic_quant_example
```

```Cpp
#include <cmath>
#include <functional>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_add_rms_norm_dynamic_quant.h"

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

// Release the created resources on normal return and error return.
struct ScopeCleanup {
    std::function<void()> release;
    ~ScopeCleanup() { release(); }
};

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
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); aclFinalize(); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); aclrtResetDevice(deviceId);
              aclFinalize(); return ret);

    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate device-side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // Call aclrtMemcpy to copy host-side data to device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); aclrtFree(*deviceAddr);
              *deviceAddr = nullptr; return ret);

    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); aclrtFree(*deviceAddr); *deviceAddr = nullptr;
              return ACL_ERROR_FAILURE);
    return 0;
}

template <typename T>
float OutputValue(T value)
{
    return static_cast<float>(value);
}

float OutputValue(short value) { return aclFloat16ToFloat(static_cast<aclFloat16>(value)); }

template <typename T>
bool CheckOutput(const char* name, void* deviceAddr, std::vector<T>& hostData, float expected, float tolerance = 0.0f)
{
    auto bytes = hostData.size() * sizeof(T);
    auto ret = aclrtMemcpy(hostData.data(), bytes, deviceAddr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy %s failed. ERROR: %d\n", name, ret); return false);
    for (size_t i = 0; i < hostData.size(); ++i) {
        float actual = OutputValue(hostData[i]);
        if (!std::isfinite(actual) || std::fabs(actual - expected) > tolerance) {
            LOG_PRINT("%s[%zu]: actual=%g, expected=%g, tolerance=%g\n", name, i, actual, expected, tolerance);
            return false;
        }
    }
    LOG_PRINT("%s: checked %zu elements, expected=%g, PASS\n", name, hostData.size(), expected);
    return true;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
    // Fill in deviceId according to the actual device.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // Handle check according to your needs.
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. Construct input and output. Custom construction is required according to the API.
    std::vector<int64_t> xShape = {2, 8};
    std::vector<int64_t> gammaShape = {8};
    std::vector<int64_t> reduceShape = {2};

    void* x1DeviceAddr = nullptr;
    void* x2DeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;
    void* smooth1DeviceAddr = nullptr;
    void* smooth2DeviceAddr = nullptr;

    void* y1DeviceAddr = nullptr;
    void* y2DeviceAddr = nullptr;
    void* xDeviceAddr = nullptr;
    void* scale1DeviceAddr = nullptr;
    void* scale2DeviceAddr = nullptr;

    aclTensor* x1 = nullptr;
    aclTensor* x2 = nullptr;
    aclTensor* gamma = nullptr;
    aclTensor* smooth1 = nullptr;
    aclTensor* smooth2 = nullptr;
    aclTensor* y1 = nullptr;
    aclTensor* y2 = nullptr;
    aclTensor* x = nullptr;
    aclTensor* scale1 = nullptr;
    aclTensor* scale2 = nullptr;

    void* workspaceAddr = nullptr;
    ScopeCleanup cleanup{[&]() {
        // Wait for the submitted asynchronous task to end before releasing device memory.
        aclrtSynchronizeStream(stream);
        for (auto* tensor : {x1, x2, gamma, smooth1, smooth2, y1, y2, x, scale1, scale2}) {
            if (tensor != nullptr) {
                aclDestroyTensor(tensor);
            }
        }
        for (auto* addr :
             {x1DeviceAddr, x2DeviceAddr, gammaDeviceAddr, smooth1DeviceAddr, smooth2DeviceAddr, y1DeviceAddr,
              y2DeviceAddr, xDeviceAddr, scale1DeviceAddr, scale2DeviceAddr, workspaceAddr}) {
            if (addr != nullptr) {
                aclrtFree(addr);
            }
        }
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
    }};

    int64_t xShapeSize = GetShapeSize(xShape);
    int64_t gammaShapeSize = GetShapeSize(gammaShape);
    int64_t reduceShapeSize = GetShapeSize(reduceShape);

    std::vector<short> x1HostData(xShapeSize, 0x3800);
    std::vector<short> x2HostData(xShapeSize, 0x3800);
    std::vector<short> gammaHostData(gammaShapeSize, 0x3e00);
    std::vector<short> smooth1HostData(gammaShapeSize, 0x3e00);
    std::vector<short> smooth2HostData(gammaShapeSize, 0x3e00);

    std::vector<int8_t> y1HostData(xShapeSize, 0);
    std::vector<int8_t> y2HostData(xShapeSize, 0);
    std::vector<short> xHostData(xShapeSize, 0);
    std::vector<float> scale1HostData(reduceShapeSize, 0.0f);
    std::vector<float> scale2HostData(reduceShapeSize, 0.0f);

    float epsilon = 1e-6;

    // Create x1 aclTensor.
    ret = CreateAclTensor(x1HostData, xShape, &x1DeviceAddr, aclDataType::ACL_FLOAT16, &x1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create x2 aclTensor.
    ret = CreateAclTensor(x2HostData, xShape, &x2DeviceAddr, aclDataType::ACL_FLOAT16, &x2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create gamma aclTensor.
    ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT16, &gamma);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create smooth1 aclTensor.
    ret = CreateAclTensor(smooth1HostData, gammaShape, &smooth1DeviceAddr, aclDataType::ACL_FLOAT16, &smooth1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create smooth2 aclTensor.
    ret = CreateAclTensor(smooth2HostData, gammaShape, &smooth2DeviceAddr, aclDataType::ACL_FLOAT16, &smooth2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create y1 aclTensor.
    ret = CreateAclTensor(y1HostData, xShape, &y1DeviceAddr, aclDataType::ACL_INT8, &y1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create y2 aclTensor.
    ret = CreateAclTensor(y2HostData, xShape, &y2DeviceAddr, aclDataType::ACL_INT8, &y2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create x aclTensor.
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create outScale1 aclTensor.
    ret = CreateAclTensor(scale1HostData, reduceShape, &scale1DeviceAddr, aclDataType::ACL_FLOAT, &scale1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create outScale2 aclTensor.
    ret = CreateAclTensor(scale2HostData, reduceShape, &scale2DeviceAddr, aclDataType::ACL_FLOAT, &scale2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. Call the CANN operator library API. Modify to the specific API.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // Call the first-phase API of aclnnAddRmsNormDynamicQuant.
    ret = aclnnAddRmsNormDynamicQuantGetWorkspaceSize(x1, x2, gamma, smooth1, smooth2, epsilon, y1, y2, x, scale1,
                                                      scale2, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddRmsNormDynamicQuantGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // Allocate device memory according to the workspaceSize computed by the first-phase API.
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // Call the second-phase API of aclnnAddRmsNormDynamicQuant.
    ret = aclnnAddRmsNormDynamicQuant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddRmsNormDynamicQuant failed. ERROR: %d\n", ret); return ret);
    // 4. (Boilerplate) Synchronously wait for the task execution to end.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Copy back and check all valid outputs. The current input is x1=x2=0.5, gamma=smooth1=smooth2=1.5.
    // Therefore x=1, both quantization results are 127, scale=2.25/sqrt(1+epsilon)/127.
    float expectedScale = 2.25f / std::sqrt(1.0f + epsilon) / 127.0f;
    float scaleTolerance = expectedScale / 8192.0f;
    bool outputsMatch = CheckOutput("y1", y1DeviceAddr, y1HostData, 127.0f);
    outputsMatch &= CheckOutput("y2", y2DeviceAddr, y2HostData, 127.0f);
    outputsMatch &= CheckOutput("x", xDeviceAddr, xHostData, 1.0f);
    outputsMatch &= CheckOutput("scale1", scale1DeviceAddr, scale1HostData, expectedScale, scaleTolerance);
    outputsMatch &= CheckOutput("scale2", scale2DeviceAddr, scale2HostData, expectedScale, scaleTolerance);

    return outputsMatch ? 0 : 1;
}
```
