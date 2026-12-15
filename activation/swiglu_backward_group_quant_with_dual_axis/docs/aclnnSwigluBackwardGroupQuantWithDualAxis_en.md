# aclnnSwigluBackwardGroupQuantWithDualAxis

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:43:38.364Z pushedAt=2026-11-25T07:56:35.184Z nl=2 -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Not supported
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

- Description: A fused operator that performs SwiGLU backward computation with optional clamp and weight, applies dynamic MX quantization using the CuBLAS algorithm to grad_x along axis -1 and axis -2 respectively, and outputs FP8 results and E8M0 scaling factors.

- Backward computation formula:

  Split x along the last dimension into a and b:

  $$
  a = \mathbf{x}[:, 0:H], \qquad b = \mathbf{x}[:, H:2H]
  $$

  When clampLimit > 0:

  $$
  a_c = \min(a, \text{clampLimit})
  $$

  $$
  b_c = \min(\max(b, -\text{clampLimit}), \text{clampLimit})
  $$

  When clampLimit=-1, $a_c=a$ and $b_c=b$. Let:

  $$
  s = \sigma(\alpha a_c) = \frac{1}{1+\exp(-\alpha a_c)}
  $$

  If weight is not passed in, $g=\mathbf{gradY}$; if weight is passed in, $g=\mathbf{gradY}\times\mathbf{weight}[:,None]$. The backward results are:

  $$
  \mathbf{grad}_{a} =
  g \times (b_c+\text{bias}) \times s
  \times (1+\alpha a_c(1-s)) \times \text{mask}_{a}
  $$

  $$
  \mathbf{grad}_{b} =
  g \times a_c \times s \times \text{mask}_{b}
  $$

  where $\text{mask}_{a}=\mathbb{I}(a\leq\text{clampLimit})$,
  $\text{mask}_{b}=\mathbb{I}(-\text{clampLimit}\leq b\leq\text{clampLimit})$.
  If Clamp is disabled, both masks are 1. The final result is:

  $$
  \mathbf{gradX} = \operatorname{concat}(\mathbf{grad}_{a}, \mathbf{grad}_{b})
  $$

- gradWeight computation formula (computed only when both weight and yOrigin are provided):

  $$
  \mathbf{gradWeight}[t] =
  \sum_{h=0}^{H-1}\mathbf{gradY}[t,h]\times\mathbf{yOrigin}[t,h]
  $$

- Dual-axis dynamic MX quantization:

  Take 32 elements as one MX quantization block, and compute the power-of-two scaling factor corresponding to the maximum absolute value within the block:

  $$
  \text{scale} =
  \operatorname{ceil\_power\_of\_two}
  \left(\frac{\operatorname{amax}}{\text{fp8\_max}}\right)
  $$

  $$
  \text{output} =
  \operatorname{cast}_{\text{dstType}}
  \left(\frac{\mathbf{gradX}}{\text{scale}}\right)
  $$

  When dstType=36, use the fp8_max corresponding to FLOAT8_E4M3FN and convert to this format; when dstType=35, use the fp8_max corresponding to FLOAT8_E5M2 and convert to this format.

  - The -1 axis quantization result consists of y1Out and scale1Out.
  - The -2 axis quantization result consists of y2Out and scale2Out.
  - The data types of both scale1Out and scale2Out are FLOAT8_E8M0.

- In the group use case, groupIndexOptional uses the cumsum mode. Let its elements be
  $\{t_0,t_1,\ldots,t_{G-1}\}$, which must satisfy:

  $$
  0 < t_0 < t_1 < \cdots < t_{G-1}=T
  $$

  Group g covers the row interval $[t_{g-1},t_g)$, where $t_{-1}=0$. groupIndexOptional is used only for the -2 axis quantization group boundaries and does not change any of the T rows in the SwiGLU backward computation.

  In the group use case, the shape of scale2Out is [floor(T/64)+G, 2H, 2]. The additional grouped rows are used to implement the group boundary offset layout, not ordinary invalid padding; the same group layout must be followed when reading scale2Out.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). The aclnnSwigluBackwardGroupQuantWithDualAxisGetWorkspaceSize API must be called first to obtain the required workspace size and the executor containing the operator computation flow. Then the aclnnSwigluBackwardGroupQuantWithDualAxis API is called to execute the computation.

```Cpp
aclnnStatus aclnnSwigluBackwardGroupQuantWithDualAxisGetWorkspaceSize(
    const aclTensor *gradY,
    const aclTensor *x,
    const aclTensor *weightOptional,
    const aclTensor *yOriginOptional,
    const aclTensor *groupIndexOptional,
    double           clampLimit,
    double           alpha,
    double           bias,
    int64_t          quantMode,
    int64_t          dstType,
    const aclTensor *y1Out,
    const aclTensor *scale1Out,
    const aclTensor *y2Out,
    const aclTensor *scale2Out,
    const aclTensor *gradWeightOutOptional,
    uint64_t        *workspaceSize,
    aclOpExecutor   **executor)
```

```Cpp
aclnnStatus aclnnSwigluBackwardGroupQuantWithDualAxis(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnSwigluBackwardGroupQuantWithDualAxisGetWorkspaceSize

- **Parameters:**

  <table><colgroup>
  <col style="width: 190px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 360px">
  <col style="width: 220px">
  <col style="width: 100px">
  <col style="width: 120px">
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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>gradY (aclTensor*)</td>
      <td>Input</td>
      <td>Backward gradient of the SwiGLU output.</td>
      <td><ul><li>Shape is [T, H].</li><li>The data type must be the same as x.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x (aclTensor*)</td>
      <td>Input</td>
      <td>Forward input of SwiGLU.</td>
      <td><ul><li>Shape is [T, 2H].</li><li>The last dimension must be a multiple of 64.</li><li>The data type must be FLOAT16 or BFLOAT16.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weightOptional (aclTensor*)</td>
      <td>Input (optional)</td>
      <td>Weight corresponding to each token.</td>
      <td><ul><li>Shape is [T].</li><li>Supported only in the group scenario.</li><li>When weight is passed in, yOrigin must be passed in together.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>yOriginOptional (aclTensor*)</td>
      <td>Input (optional)</td>
      <td>Original value of the SwiGLU forward output, used to compute gradWeight.</td>
      <td><ul><li>Shape is [T, H], which must be the same as gradY.</li><li>The data type must be the same as x.</li><li>Must be passed in together with weight.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>groupIndexOptional (aclTensor*)</td>
      <td>Input (optional)</td>
      <td>Boundary of group quantization.</td>
      <td><ul><li>Shape is [G], dtype is INT64.</li><li>Uses the cumsum mode. When T&gt;0, it is strictly increasing and the last element is T.</li><li>A null pointer indicates the non-group scenario.</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>clampLimit (double)</td>
      <td>Input</td>
      <td>Clamp backward propagation threshold.</td>
      <td><ul><li>Value is -1.0 or greater than 0.</li><li>-1.0 indicates that Clamp is not enabled.</li></ul></td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha (double)</td>
      <td>Input</td>
      <td>Alpha coefficient of the SwiGLU variant.</td>
      <td>Alpha coefficient. The value must be greater than 0.</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>bias (double)</td>
      <td>Input</td>
      <td>Bias coefficient of the SwiGLU variant.</td>
      <td>Bias coefficient.</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantMode (int64_t)</td>
      <td>Input</td>
      <td>Quantization mode.</td>
      <td>Currently only 1 is supported, indicating dual-axis MX quantization.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstType (int64_t)</td>
      <td>Input</td>
      <td>FP8 output type.</td>
      <td>35 indicates FLOAT8_E5M2, and 36 indicates FLOAT8_E4M3FN.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1Out (aclTensor*)</td>
      <td>Output</td>
      <td>-1 axis quantization result.</td>
      <td>Shape is the same as x. The data type is determined by dstType.</td>
      <td>FLOAT8_E4M3FN, FLOAT8_E5M2</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale1Out (aclTensor*)</td>
      <td>Output</td>
      <td>-1 axis MX scale factor.</td>
      <td>Shape is [T, ceil(2H/64), 2], dtype is FLOAT8_E8M0.</td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>y2Out (aclTensor*)</td>
      <td>Output</td>
      <td>-2 axis quantization result.</td>
      <td>Shape is the same as x. The data type is determined by dstType.</td>
      <td>FLOAT8_E4M3FN, FLOAT8_E5M2</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale2Out (aclTensor*)</td>
      <td>Output</td>
      <td>-2 axis MX scale factor.</td>
      <td><ul><li>Non-group: shape is [ceil(T/64), 2H, 2].</li><li>Group: shape is [floor(T/64)+G, 2H, 2]. The additional rows are used for the group offset layout.</li><li>dtype is FLOAT8_E8M0.</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradWeightOutOptional (aclTensor*)</td>
      <td>Output (optional)</td>
      <td>Gradient of weight.</td>
      <td><ul><li>Output only when weight and yOrigin are passed in together.</li><li>Shape is [T], dtype is the same as weight.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the Device-side workspace size required for operator execution, in bytes.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the executor containing the operator execution flow, used for the second-phase API.</td>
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

  The first-phase API performs input parameter validation. Errors include:

  <table><colgroup>
  <col style="width: 260px">
  <col style="width: 130px">
  <col style="width: 760px">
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
      <td>A required input, output, or workspace/executor pointer is null.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The input/output data type, data format, shape, or attribute value does not satisfy the constraints.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>The current platform is not within the supported range of the operator.</td>
    </tr>
  </tbody>
  </table>

## aclnnSwigluBackwardGroupQuantWithDualAxis

- **Parameters:**

  <table><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 850px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Size of the Device-side workspace, in bytes. Pass in the value returned by the first-phase API aclnnSwigluBackwardGroupQuantWithDualAxisGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Operator executor returned by the first-phase API.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the task to execute.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation is supported by default.
- Batch consistency is not supported.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_swiglu_backward_group_quant_with_dual_axis.h"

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

int Init(int32_t deviceId, aclrtStream* stream)
{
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
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

template <typename T>
int CreateAclTensorWithValue(const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
                             aclTensor** tensor, T value)
{
    int64_t shapeSize = GetShapeSize(shape);
    std::vector<T> hostData(shapeSize, value);
    return CreateAclTensor(hostData, shape, deviceAddr, dataType, tensor);
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> gradYShape = {128, 64};
    std::vector<int64_t> xShape = {128, 128};
    std::vector<int64_t> weightShape = {128};
    std::vector<int64_t> groupIndexShape = {2};
    std::vector<int64_t> y1Shape = {128, 128};
    std::vector<int64_t> scale1Shape = {128, 2, 2};
    std::vector<int64_t> scale2Shape = {4, 128, 2};

    void* gradYDeviceAddr = nullptr;
    void* xDeviceAddr = nullptr;
    void* weightDeviceAddr = nullptr;
    void* yOriginDeviceAddr = nullptr;
    void* groupIndexDeviceAddr = nullptr;
    void* y1DeviceAddr = nullptr;
    void* scale1DeviceAddr = nullptr;
    void* y2DeviceAddr = nullptr;
    void* scale2DeviceAddr = nullptr;
    void* gradWeightDeviceAddr = nullptr;

    aclTensor* gradYTensor = nullptr;
    aclTensor* xTensor = nullptr;
    aclTensor* weightTensor = nullptr;
    aclTensor* yOriginTensor = nullptr;
    aclTensor* groupIndexTensor = nullptr;
    aclTensor* y1Tensor = nullptr;
    aclTensor* scale1Tensor = nullptr;
    aclTensor* y2Tensor = nullptr;
    aclTensor* scale2Tensor = nullptr;
    aclTensor* gradWeightTensor = nullptr;

    int64_t gradYSize = GetShapeSize(gradYShape);
    std::vector<aclFloat16> gradYHostData(gradYSize, aclFloatToFloat16(0.0f));
    for (int64_t i = 0; i < gradYSize; i++) {
        gradYHostData[i] = aclFloatToFloat16(static_cast<float>(i % 10) * 0.1f);
    }

    int64_t xSize = GetShapeSize(xShape);
    std::vector<aclFloat16> xHostData(xSize, aclFloatToFloat16(0.0f));
    for (int64_t i = 0; i < xSize; i++) {
        xHostData[i] = aclFloatToFloat16(static_cast<float>((i % 20) - 10) * 0.5f);
    }

    int64_t weightSize = GetShapeSize(weightShape);
    std::vector<float> weightHostData(weightSize, 0.0f);
    for (int64_t i = 0; i < weightSize; i++) {
        weightHostData[i] = static_cast<float>((i % 5) + 1) * 0.2f;
    }

    int64_t yOriginSize = GetShapeSize(gradYShape);
    std::vector<aclFloat16> yOriginHostData(yOriginSize, aclFloatToFloat16(0.0f));
    for (int64_t i = 0; i < yOriginSize; i++) {
        yOriginHostData[i] = aclFloatToFloat16(static_cast<float>((i % 8) + 1) * 0.3f);
    }

    int64_t groupIndexSize = GetShapeSize(groupIndexShape);
    std::vector<int64_t> groupIndexHostData(groupIndexSize, 0);
    int64_t groupStride = gradYShape[0] / groupIndexSize;
    for (int64_t i = 0; i < groupIndexSize; i++) {
        groupIndexHostData[i] = (i + 1) * groupStride;
    }

    ret = CreateAclTensor(gradYHostData, gradYShape, &gradYDeviceAddr, aclDataType::ACL_FLOAT16, &gradYTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(weightHostData, weightShape, &weightDeviceAddr, aclDataType::ACL_FLOAT, &weightTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(yOriginHostData, gradYShape, &yOriginDeviceAddr, aclDataType::ACL_FLOAT16, &yOriginTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(groupIndexHostData, groupIndexShape, &groupIndexDeviceAddr, aclDataType::ACL_INT64,
                          &groupIndexTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorWithValue<uint8_t>(y1Shape, &y1DeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &y1Tensor, 0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorWithValue<uint8_t>(scale1Shape, &scale1DeviceAddr, aclDataType::ACL_FLOAT8_E8M0,
                                            &scale1Tensor, 0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorWithValue<uint8_t>(y1Shape, &y2DeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &y2Tensor, 0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorWithValue<uint8_t>(scale2Shape, &scale2DeviceAddr, aclDataType::ACL_FLOAT8_E8M0,
                                            &scale2Tensor, 0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorWithValue<float>(weightShape, &gradWeightDeviceAddr, aclDataType::ACL_FLOAT,
                                          &gradWeightTensor, 0.0f);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    double clampLimit = -1.0f;
    double alpha = 1.702f;
    double bias = 0.0f;
    int64_t quantMode = 1;
    int64_t dstType = 36;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    ret = aclnnSwigluBackwardGroupQuantWithDualAxisGetWorkspaceSize(
        gradYTensor, xTensor, weightTensor, yOriginTensor, groupIndexTensor, clampLimit, alpha, bias, quantMode,
        dstType, y1Tensor, scale1Tensor, y2Tensor, scale2Tensor, gradWeightTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnSwigluBackwardGroupQuantWithDualAxisGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnSwigluBackwardGroupQuantWithDualAxis(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwigluBackwardGroupQuantWithDualAxis failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    auto y1ResultSize = GetShapeSize(y1Shape);
    std::vector<uint8_t> y1ResultData(y1ResultSize, 0);
    ret = aclrtMemcpy(y1ResultData.data(), y1ResultData.size() * sizeof(uint8_t), y1DeviceAddr,
                      y1ResultSize * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y1 result from device to host failed. ERROR: %d\n", ret);
              return ret);

    LOG_PRINT("y1 output (first 10 elements):\n");
    for (int64_t i = 0; i < 10 && i < y1ResultSize; i++) {
        LOG_PRINT("y1[%ld] = %d\n", i, static_cast<int>(y1ResultData[i]));
    }

    auto scale1ResultSize = GetShapeSize(scale1Shape);
    std::vector<uint8_t> scale1ResultData(scale1ResultSize, 0);
    ret = aclrtMemcpy(scale1ResultData.data(), scale1ResultData.size() * sizeof(uint8_t), scale1DeviceAddr,
                      scale1ResultSize * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy scale1 result from device to host failed. ERROR: %d\n", ret);
              return ret);

    LOG_PRINT("scale1 output (first 10 elements):\n");
    for (int64_t i = 0; i < 10 && i < scale1ResultSize; i++) {
        LOG_PRINT("scale1[%ld] = %d\n", i, static_cast<int>(scale1ResultData[i]));
    }

    auto y2ResultSize = GetShapeSize(y1Shape);
    std::vector<uint8_t> y2ResultData(y2ResultSize, 0);
    ret = aclrtMemcpy(y2ResultData.data(), y2ResultData.size() * sizeof(uint8_t), y2DeviceAddr,
                      y2ResultSize * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y2 result from device to host failed. ERROR: %d\n", ret);
              return ret);

    LOG_PRINT("y2 output (first 10 elements):\n");
    for (int64_t i = 0; i < 10 && i < y2ResultSize; i++) {
        LOG_PRINT("y2[%ld] = %d\n", i, static_cast<int>(y2ResultData[i]));
    }

    auto scale2ResultSize = GetShapeSize(scale2Shape);
    std::vector<uint8_t> scale2ResultData(scale2ResultSize, 0);
    ret = aclrtMemcpy(scale2ResultData.data(), scale2ResultData.size() * sizeof(uint8_t), scale2DeviceAddr,
                      scale2ResultSize * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy scale2 result from device to host failed. ERROR: %d\n", ret);
              return ret);

    LOG_PRINT("scale2 output (first 10 elements):\n");
    for (int64_t i = 0; i < 10 && i < scale2ResultSize; i++) {
        LOG_PRINT("scale2[%ld] = %d\n", i, static_cast<int>(scale2ResultData[i]));
    }

    auto gradWeightResultSize = GetShapeSize(weightShape);
    std::vector<float> gradWeightResultData(gradWeightResultSize, 0);
    ret = aclrtMemcpy(gradWeightResultData.data(), gradWeightResultData.size() * sizeof(float), gradWeightDeviceAddr,
                      gradWeightResultSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy gradWeight result from device to host failed. ERROR: %d\n", ret);
              return ret);

    LOG_PRINT("gradWeight output (first 10 elements):\n");
    for (int64_t i = 0; i < 10 && i < gradWeightResultSize; i++) {
        LOG_PRINT("gradWeight[%ld] = %f\n", i, gradWeightResultData[i]);
    }

    aclDestroyTensor(gradYTensor);
    aclDestroyTensor(xTensor);
    aclDestroyTensor(weightTensor);
    aclDestroyTensor(yOriginTensor);
    aclDestroyTensor(groupIndexTensor);
    aclDestroyTensor(y1Tensor);
    aclDestroyTensor(scale1Tensor);
    aclDestroyTensor(y2Tensor);
    aclDestroyTensor(scale2Tensor);
    aclDestroyTensor(gradWeightTensor);

    aclrtFree(gradYDeviceAddr);
    aclrtFree(xDeviceAddr);
    aclrtFree(weightDeviceAddr);
    aclrtFree(yOriginDeviceAddr);
    aclrtFree(groupIndexDeviceAddr);
    aclrtFree(y1DeviceAddr);
    aclrtFree(scale1DeviceAddr);
    aclrtFree(y2DeviceAddr);
    aclrtFree(scale2DeviceAddr);
    aclrtFree(gradWeightDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```
