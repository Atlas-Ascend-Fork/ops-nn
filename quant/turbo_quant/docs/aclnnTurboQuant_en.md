# aclnnTurboQuant

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Not supported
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

## Description

TurboQuant normalizes the KV latent of MLA per token and generates 4-bit quantization indexes based on 16 ascending Lloyd-Max codebook centroids. It also outputs the L2 norm `scale` of each token.

For the `i`-th row of the input `latent`, the computation process is as follows:

$$
scale_i = \sqrt{\sum_d latent_{i,d}^2 + 10^{-16}}
$$

$$
u_{i,d} = latent_{i,d} / scale_i
$$

$$
nibble_{i,d} = \sum_{b=0}^{14} [u_{i,d} \ge (centroids_b + centroids_{b+1}) / 2]
$$

$$
y_{i,k} = nibble_{i,2k} | (nibble_{i,2k+1} \ll 4)
$$

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call `aclnnTurboQuantGetWorkspaceSize` to obtain the workspace size and the executor. Then call `aclnnTurboQuant` to perform the computation.

## Prototype

```cpp
aclnnStatus aclnnTurboQuantGetWorkspaceSize(
  const aclTensor *latent,
  const aclTensor *centroids,
  const aclTensor *y,
  const aclTensor *scale,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnTurboQuant(
  void          *workspace,
  uint64_t      workspaceSize,
  aclOpExecutor *executor,
  aclrtStream   stream)
```

## aclnnTurboQuantGetWorkspaceSize

- **Parameters:**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 350px">
  <col style="width: 250px">
  <col style="width: 100px">
  <col style="width: 100px">
  <col style="width: 100px">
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
      <td>latent (const aclTensor*)</td>
      <td>Input</td>
      <td>KV latent to be compressed, corresponding to latent in the formula.</td>
      <td><ul><li>Empty tensors are supported.</li><li>It must be FLOAT32 and 2D, and the last dimension must be 512.</li><li>It must have completed the signed Hadamard rotation and must not be normalized.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>[numTokens, 512]</td>
      <td>×</td>
    </tr>
    <tr>
      <td>centroids (const aclTensor*)</td>
      <td>Input</td>
      <td>Lloyd-Max codebook centroids, corresponding to centroids in the formula.</td>
      <td><ul><li>Empty tensors are not supported.</li><li>It must be 1D with exactly 16 FLOAT32 elements, arranged in ascending order.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>[16]</td>
      <td>×</td>
    </tr>
    <tr>
      <td>y (const aclTensor*)</td>
      <td>Output</td>
      <td>Packed 4-bit indexes, corresponding to y in the formula.</td>
      <td><ul><li>Empty tensors are not supported.</li><li>It must be created in advance.</li><li>The low nibble stores the indexes of even dimensions.</li></ul></td>
      <td>UINT8</td>
      <td>ND</td>
      <td>[numTokens, 256]</td>
      <td>×</td>
    </tr>
    <tr>
      <td>scale (const aclTensor*)</td>
      <td>Output</td>
      <td>L2 norm of each token, corresponding to scale in the formula.</td>
      <td><ul><li>Empty tensors are not supported.</li><li>It must be created in advance.</li></ul></td>
      <td>FLOAT16</td>
      <td>ND</td>
      <td>[numTokens]</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be applied on the Device side.</td>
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
  </tbody></table>

- **Return Value:**

  aclnnStatus: Returns the status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API validates the input parameters and returns an error in the following scenarios:

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>latent, centroids, y, scale, workspaceSize, or executor is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>The data type of latent or centroids is not within the supported range.</td>
    </tr>
    <tr>
      <td>The rank of latent is not 2, or the shape of centroids is not [16].</td>
    </tr>
    <tr>
      <td>The shape of latent does not satisfy the validation conditions (numTokens is less than -1, or headDim is neither 512 nor -1).</td>
    </tr>
    <tr>
      <td>The shape of y or scale is inconsistent with the deduced result.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>The current platform is not within the supported platform range.</td>
    </tr>
  </tbody></table>

## aclnnTurboQuant

- **Parameters:**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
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
      <td>Workspace memory address applied on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size applied on the Device side, obtained by the first-phase API aclnnTurboQuantGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Executor of the op. Contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the Stream for executing tasks.</td>
    </tr>
  </tbody></table>
- **Return Value:**

  aclnnStatus: Returns the status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
  - aclnnTurboQuant defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For details about compilation and execution, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <cmath>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_turbo_quant.h"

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

constexpr int64_t NUM_TOKENS = 2;
constexpr int64_t HEAD_DIM = 512;
constexpr int64_t PACKED_BYTES = HEAD_DIM / 2;
constexpr int64_t N_CENT = 16;

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

void PrintOutResult(std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<uint8_t> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    // Print only the first 8 bytes of the first y; each byte carries two 4-bit quantization values
    for (int64_t i = 0; i < 8; i++) {
        LOG_PRINT("y[0][%ld] is: %u\n", i, static_cast<uint32_t>(resultData[i]));
    }
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // Boilerplate: initialize resources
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
    // Call aclrtMalloc to allocate device-side memory
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host-side data to device-side memory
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
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed. dtype=%d, rank=%zu, bytes=%ld\n",
                                            static_cast<int>(dataType), shape.size(), size);
              return 1);
    return 0;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream, refer to the acl API manual
    // Set deviceId based on your actual device
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Construct inputs and outputs based on the API definitions
    std::vector<int64_t> latentShape = {NUM_TOKENS, HEAD_DIM};
    std::vector<int64_t> centroidsShape = {N_CENT};
    std::vector<int64_t> yShape = {NUM_TOKENS, PACKED_BYTES};
    std::vector<int64_t> scaleShape = {NUM_TOKENS};

    void* latentDeviceAddr = nullptr;
    void* centroidsDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* scaleDeviceAddr = nullptr;

    aclTensor* latent = nullptr;
    aclTensor* centroids = nullptr;
    aclTensor* y = nullptr;
    aclTensor* scale = nullptr;

    // latent has completed the signed Hadamard rotation and is not normalized; fill it with deterministic values here
    std::vector<float> latentHostData(NUM_TOKENS * HEAD_DIM);
    for (int64_t i = 0; i < NUM_TOKENS * HEAD_DIM; i++) {
        latentHostData[i] = std::sin(static_cast<float>(i) * 0.01f) / std::sqrt(static_cast<float>(HEAD_DIM));
    }
    // The codebook must be in ascending order, with 16 Lloyd-Max centroids from N(0, 1/HEAD_DIM)
    std::vector<float> centroidsHostData = {
        -0.1209128f, -0.0911112f, -0.0711246f, -0.0551360f, -0.0413207f, -0.0287497f, -0.0170049f, -0.0056868f,
        0.0054729f,  0.0168041f,  0.0285761f,  0.0410862f,  0.0549298f,  0.0710182f,  0.0911537f,  0.1203780f};
    std::vector<uint8_t> yHostData(NUM_TOKENS * PACKED_BYTES, 0);
    std::vector<uint16_t> scaleHostData(NUM_TOKENS, 0);

    // Create the latent aclTensor
    ret = CreateAclTensor(latentHostData, latentShape, &latentDeviceAddr, aclDataType::ACL_FLOAT, &latent);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the centroids aclTensor
    ret = CreateAclTensor(centroidsHostData, centroidsShape, &centroidsDeviceAddr, aclDataType::ACL_FLOAT, &centroids);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the y aclTensor
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_UINT8, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(scaleHostData, scaleShape, &scaleDeviceAddr, aclDataType::ACL_FLOAT16, &scale);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. Call the CANN operator library API. Change it to the specific API name.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // Call the first-phase API of aclnnTurboQuant
    ret = aclnnTurboQuantGetWorkspaceSize(latent, centroids, y, scale, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTurboQuantGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // Allocate device memory based on the workspaceSize calculated by the first-phase API
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // Call the second-phase API of aclnnTurboQuant
    ret = aclnnTurboQuant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTurboQuant failed. ERROR: %d\n", ret); return ret);

    // 4. (Boilerplate) Synchronously wait for the task execution to complete
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Obtain the output values. Copy the results from device-side memory to the host side;
    //    Modify this based on the specific API definitions.
    PrintOutResult(yShape, &yDeviceAddr);

    // 6. Release aclTensor. Modify this based on the specific API definitions.
    aclDestroyTensor(latent);
    aclDestroyTensor(centroids);
    aclDestroyTensor(y);
    aclDestroyTensor(scale);

    // 7. Release device resources
    aclrtFree(latentDeviceAddr);
    aclrtFree(centroidsDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(scaleDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```
