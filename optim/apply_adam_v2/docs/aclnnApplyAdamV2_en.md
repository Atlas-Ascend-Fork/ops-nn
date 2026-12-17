# aclnnApplyAdamV2

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:35:11.068Z pushedAt=2026-11-25T07:56:35.627Z nl=2 -->

## Applicable Products

The following support status applies to the `aclnnApplyAdamV2` API provided in this repository. For other call methods of the ApplyAdamV2 operator, see [Operator Description](../README.md).

<!-- npu="960" id8 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id8 -->
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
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

- **Description:** Implements parameter update of the Adam (Adaptive Moment Estimation) optimizer, supporting two modes: `adam` and `mbart_adam`. `varRef`, `mRef`, and `vRef` are all updated in-place, saving the updated model parameter, first-order moment estimate, and second-order moment estimate respectively.
- **Formula:** Let the input model parameter, first-order moment estimate, second-order moment estimate, and gradient be $\mathrm{var}$, $m$, $v$, and $g$ respectively, the learning rate be $\mathrm{lr}$, and the weight decay coefficient be $\mathrm{wd}$. $\beta_1$ and $\beta_2$ are the decay rates of the moment estimates, $\epsilon$ is the numerical stability constant, and $s$ is the update step size.

  In `adam` mode, only when `maxGradNormOptional` is provided, its value is greater than 0, and `globalGradNorm` is a finite value greater than 1, $\tilde{g} = g / \mathrm{globalGradNorm}$ is used; in other cases, $\tilde{g} = g$ is used. When `globalGradNorm` is NaN, Inf, or less than `1e-10`, the gradient is not scaled. `maxGradNormOptional` serves as the clipping switch, and its value is not used as the scaling numerator.

  In `mbart_adam` mode, $\tilde{g} = g$ is used, and the above gradient scaling is not performed.

  The following formulas are all computed element-wise. Both modes first compute:

  $$
  m_{\mathrm{new}} = \beta_1 \cdot m + (1 - \beta_1) \cdot \tilde{g}
  $$

  $$
  v_{\mathrm{new}} = \beta_2 \cdot v + (1 - \beta_2) \cdot \tilde{g}^2
  $$

  $$
  u = \frac{m_{\mathrm{new}}}{\sqrt{v_{\mathrm{new}}} + \epsilon}
  $$

  The `adam` mode update is:

  $$
  \mathrm{var}_{\mathrm{new}} = \mathrm{var} - \mathrm{lr} \cdot \left(u + \mathrm{wd} \cdot \mathrm{var}\right)
  $$

  The `mbart_adam` mode update is:

  $$
  \mathrm{var}_{\mathrm{new}} = \mathrm{var} - \left(s \cdot u + \mathrm{wd} \cdot (\mathrm{lr} \cdot \mathrm{var})\right)
  $$

  When `weightDecay` is 0, the decay term is skipped. The update step size $s$ is specified by `stepSizeOptional`, used only in `mbart_adam` mode, and defaults to `lr` when absent; it does not participate in computation in `adam` mode. The API does not compute the bias correction of the moment estimates internally; the caller computes the corresponding update coefficient when needed.

## Prototype

This operator uses the [two-phase API](../../../docs/en/context/two_phase_api.md): first call `aclnnApplyAdamV2GetWorkspaceSize` to obtain the workspace size and executor, then call `aclnnApplyAdamV2` to submit the computation.

The header file is `aclnnop/aclnn_apply_adam_v2.h`, or the operator repository master header file `aclnnop/aclnn_ops_nn.h`; the link library is `libopapi_nn.so`.

```cpp
aclnnStatus aclnnApplyAdamV2GetWorkspaceSize(
    aclTensor *varRef,
    aclTensor *mRef,
    aclTensor *vRef,
    const aclTensor *lr,
    const aclTensor *beta1,
    const aclTensor *beta2,
    const aclTensor *epsilon,
    const aclTensor *grad,
    const aclTensor *maxGradNormOptional,
    const aclTensor *globalGradNorm,
    const aclTensor *weightDecay,
    const aclTensor *stepSizeOptional,
    char *adamModeOptional,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnApplyAdamV2(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

## aclnnApplyAdamV2GetWorkspaceSize

### Parameters

The following tensors are all on the Device side, with the data format [ND](../../../docs/en/context/data_format.md). All provided tensor data types must be consistent with `varRef`, supporting FLOAT16 (16-bit floating point) and FLOAT32 (32-bit floating point). shape indicates the shape, and dtype indicates the data type; scalar parameters are passed in as tensors with shape `[]` or `[1]`.

| Parameter | Input/Output | Description and Constraints |
|:-------|:----------|:-----------|
| varRef (aclTensor*) | Input/Output | The model parameter to be updated. The number of dimensions ranges from 0 to 8. After computation, $\mathrm{var}_{\mathrm{new}}$ is saved in-place. |
| mRef (aclTensor*) | Input/Output | The first-order moment estimate, consistent with the shape and dtype of `varRef`. After computation, $m_{\mathrm{new}}$ is saved in-place. |
| vRef (aclTensor*) | Input/Output | The second-order moment estimate, consistent with the shape and dtype of `varRef`. After computation, $v_{\mathrm{new}}$ is saved in-place. |
| lr (const aclTensor*) | Input | The learning rate scalar. |
| beta1 (const aclTensor*) | Input | The first-order moment decay rate scalar. |
| beta2 (const aclTensor*) | Input | The second-order moment decay rate scalar. |
| epsilon (const aclTensor*) | Input | The numerical stability constant scalar. |
| grad (const aclTensor*) | Input | The gradient, consistent with the shape and dtype of `varRef`. |
| maxGradNormOptional (const aclTensor*) | Input | The optional gradient clipping control scalar. When `nullptr` is passed in, gradient scaling is not performed. Used only in `adam` mode. |
| globalGradNorm (const aclTensor*) | Input | The global gradient norm scalar. A mandatory input that participates in computation only when clipping is enabled in `adam` mode. |
| weightDecay (const aclTensor*) | Input | The weight decay coefficient scalar. |
| stepSizeOptional (const aclTensor*) | Input | The optional update step size scalar. In `mbart_adam` mode, `lr` is used when `nullptr` is passed in; in `adam` mode, its value is ignored. |
| adamModeOptional (char*) | Input | A null-terminated mode string. Only `"adam"` and `"mbart_adam"` are supported. When `nullptr` is passed in, `"adam"` is used by default. |
| workspaceSize (uint64_t*) | Output | Returns the number of bytes of Device-side workspace required for computation. Must not be `nullptr`. |
| executor (aclOpExecutor**) | Output | Returns the executor containing the operator computation flow. Must not be `nullptr`. |

### Return Value

Returns `aclnnStatus`. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

- `ACLNN_SUCCESS` (0): The first-phase API executes successfully.
- `ACLNN_ERR_PARAM_NULLPTR` (161001): A mandatory compute input or the executor output pointer is null.
- `ACLNN_ERR_PARAM_INVALID` (161002): An input data type is unsupported, or the input data types differ.
- `ACLNN_ERR_INNER_TILING_ERROR` (561002): Tiling fails, for example, when the state and gradient shapes differ, the rank exceeds 8, a scalar tensor has an invalid shape, or `adamModeOptional` is invalid.
- Other non-zero return values: Execution fails during parameter validation, operator matching, or tiling. Locate the issue based on the Error Code and error log. Success of the first-phase API does not mean that the Device computation is complete.

## aclnnApplyAdamV2

### Parameters

| Parameter | Input/Output | Description |
|:-------|:----------|:-----|
| workspace (void*) | Input | The Device-side workspace address. When the size returned by the first phase is 0, `nullptr` can be passed in; otherwise, memory of at least `workspaceSize` bytes must be allocated. |
| workspaceSize (uint64_t) | Input | The workspace size returned by the first-phase API. |
| executor (aclOpExecutor*) | Input | The executor returned by the first-phase API. |
| stream (aclrtStream) | Input | The stream on which the computation is executed. |

### Return Value

Returns `aclnnStatus`, where 0 indicates that the task is submitted successfully. The API uses asynchronous execution. Before reading the updated `varRef`, `mRef`, and `vRef`, wait for the corresponding stream to complete; before the computation is complete, keep the tensor data and workspace valid.

## Constraints

- The shape and dtype of `varRef`, `mRef`, `vRef`, and `grad` must be exactly the same. Broadcasting among these four tensors is not supported.
- `varRef`, `mRef`, `vRef`, and `grad` support non-contiguous ND tensors, such as transposed views or strided slices. The API makes non-contiguous inputs contiguous for computation and writes the updated `varRef`, `mRef`, and `vRef` back to their original views.
- FLOAT16 and FLOAT32 are supported; BFLOAT16 is not supported. All provided scalar tensors use the same dtype as `varRef`.
- All inputs are on the same Device. When calling this API, provide a determined non-negative shape. Do not pass the unknown dimension `-1` or unknown number of dimensions `-2` from a Graph Engine (GE) graph directly to this API.
- Empty tensors with valid metadata are supported. The shapes of the three state tensors remain unchanged, and no numerical computation is performed.
- Both `maxGradNormOptional` and `stepSizeOptional` can be omitted, but `globalGradNorm` and `weightDecay` are still mandatory tensors.
- `varRef`, `mRef`, and `vRef` are three independent state variables. The caller should provide independent storage to avoid storage overlap with other compute inputs.
- The value range follows [ApplyAdamV2 Constraints](../README_en.md#numerical-range). `vRef` indicates a non-negative second-order moment, while `mRef` and `grad` may be negative. The caller should ensure that the parameters and intermediate results conform to the numerical domain of the Adam update.
- This API performs pure element-wise computation with no cross-core reduction or atomic accumulation and defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_apply_adam_v2.h"

namespace {
struct Resources {
    int32_t deviceId = 0;
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    std::vector<void*> allocations;
    std::vector<aclTensor*> tensors;

    ~Resources()
    {
        if (stream != nullptr) {
            (void)aclrtSynchronizeStream(stream);
        }
        for (auto* tensor : tensors) {
            (void)aclDestroyTensor(tensor);
        }
        for (auto* allocation : allocations) {
            (void)aclrtFree(allocation);
        }
        if (stream != nullptr) {
            (void)aclrtDestroyStream(stream);
        }
        if (deviceSet) {
            (void)aclrtResetDevice(deviceId);
        }
        if (initialized) {
            (void)aclFinalize();
        }
    }
};

bool CheckStatus(int status, const char* operation)
{
    if (status != 0) {
        std::fprintf(stderr, "%s failed: %d\n", operation, status);
        return false;
    }
    return true;
}

bool CreateTensor(Resources& resources, const std::vector<float>& values, const std::vector<int64_t>& shape,
                  aclTensor** tensor)
{
    const size_t bytes = values.size() * sizeof(float);
    void* data = nullptr;
    if (!CheckStatus(aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc")) {
        return false;
    }
    resources.allocations.push_back(data);
    if (!CheckStatus(aclrtMemcpy(data, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy")) {
        return false;
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t i = shape.size(); i > 1; --i) {
        strides[i - 2] = shape[i - 1] * strides[i - 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                              shape.size(), data);
    if (*tensor == nullptr) {
        std::fprintf(stderr, "aclCreateTensor failed\n");
        return false;
    }
    resources.tensors.push_back(*tensor);
    return true;
}
} // namespace

int main()
{
    // Initialize the runtime, select a device and create a stream.
    Resources resources;
    if (!CheckStatus(aclInit(nullptr), "aclInit")) {
        return 1;
    }
    resources.initialized = true;
    if (!CheckStatus(aclrtSetDevice(resources.deviceId), "aclrtSetDevice")) {
        return 1;
    }
    resources.deviceSet = true;
    if (!CheckStatus(aclrtCreateStream(&resources.stream), "aclrtCreateStream")) {
        return 1;
    }

    // Create the input tensors in device memory, in API parameter order:
    // var, m, v, lr, beta1, beta2, epsilon, grad, maxGradNorm, globalGradNorm, weightDecay, stepSize.
    const std::array<std::vector<float>, 12> values = {{{2.0f, -4.0f},
                                                        {0.0f, 0.0f},
                                                        {4.0f, 16.0f},
                                                        {0.25f},
                                                        {0.5f},
                                                        {0.5f},
                                                        {0.5f},
                                                        {2.0f, -4.0f},
                                                        {-1.0f},
                                                        {0.0f},
                                                        {0.0f},
                                                        {0.125f}}};
    std::array<aclTensor*, 12> inputs = {};
    for (size_t i = 0; i < inputs.size(); ++i) {
        const std::vector<int64_t> shape = (i < 3 || i == 7) ? std::vector<int64_t>{2} : std::vector<int64_t>{1};
        if (!CreateTensor(resources, values[i], shape, &inputs[i])) {
            return 1;
        }
    }

    // Query the workspace size and execution plan, then allocate workspace if needed.
    char adamMode[] = "adam";
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto status = aclnnApplyAdamV2GetWorkspaceSize(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
                                                   inputs[6], inputs[7], inputs[8], inputs[9], inputs[10], inputs[11],
                                                   adamMode, &workspaceSize, &executor);
    if (!CheckStatus(status, "aclnnApplyAdamV2GetWorkspaceSize")) {
        return 1;
    }
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        if (!CheckStatus(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace")) {
            return 1;
        }
        resources.allocations.push_back(workspace);
    }
    // Submit the update and wait for completion before reading the in-place results.
    if (!CheckStatus(aclnnApplyAdamV2(workspace, workspaceSize, executor, resources.stream), "aclnnApplyAdamV2") ||
        !CheckStatus(aclrtSynchronizeStream(resources.stream), "aclrtSynchronizeStream")) {
        return 1;
    }

    const char* names[] = {"var", "m", "v"};
    for (size_t i = 0; i < 3; ++i) {
        std::array<float, 2> result = {};
        if (!CheckStatus(aclrtMemcpy(result.data(), sizeof(result), resources.allocations[i], sizeof(result),
                                     ACL_MEMCPY_DEVICE_TO_HOST),
                         "aclrtMemcpy result")) {
            return 1;
        }
        std::printf("%s = [%.6f, %.6f]\n", names[i], result[0], result[1]);
    }
    return 0;
}
```
