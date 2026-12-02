# aclnnThnnFusedGruCell

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id2 -->

<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not supported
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

- API functions: Completes the gated fusion computation of a single time step of the GRU (Gated Recurrent Unit). The two gated pre-activations (input side and hidden side), the previous hidden state, and the optional two biases are taken as input, and one call produces the new hidden state hy and the intermediate quantity storage reused by the backward computation. It is suitable for step-by-step inference of recurrent neural networks or high-frequency single-step computations in training.
- Computation formula: The gated pre-activations input_gates and hidden_gates are split into three equal parts along the last dimension in the gate order [r, z, n] as gi_r, gi_z, gi_n and gh_r, gh_z, gh_n. The two biases are also split into three equal parts as b1_r, b1_z, b1_n and b2_r, b2_z, b2_n and broadcast along the batch dimension. hx is the previous hidden state.

  $$
  rg = \frac{1}{1 + e^{-(gi_r + gh_r + b1_r + b2_r)}}
  $$

  $$
  zg = \frac{1}{1 + e^{-(gi_z + gh_z + b1_z + b2_z)}}
  $$

  $$
  ng = \tanh(gi_n + b1_n + rg \times (gh_n + b2_n))
  $$

  $$
  hy = ng + zg \times (hx - ng)
  $$

  $$
  storage = [rg \mid zg \mid ng \mid hx \mid (gh_n + b2_n)]
  $$

- Formula variables: B is the batch dimension size, and H is the hidden dimension size. gi, gh, b1, and b2 are the segments of input_gates, hidden_gates, input_bias, and hidden_bias split into three equal parts in the gate order, respectively. hx is the previous hidden state. hy is the new hidden state. storage is the intermediate quantity reused in backward, with five segments [rg, zg, ng, hx, gh_n+b2_n] concatenated along the last dimension, each with H columns. When input_bias and hidden_bias are omitted (null pointers are passed), they are equivalent to all-zero biases.
- Precision description: FLOAT16 and BFLOAT16 inputs complete the sigmoid, tanh, and multiply-add computations at the float32 intermediate precision, and the computation results are rounded back to the original data type. The output data type is the same as the input.

## Prototype

Each operator is a two-phase API. You must first call the "aclnnThnnFusedGruCellGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation process, and then call the "aclnnThnnFusedGruCell" API to execute the computation.

```cpp
aclnnStatus aclnnThnnFusedGruCellGetWorkspaceSize(
  const aclTensor  *inputGates,
  const aclTensor  *hiddenGates,
  const aclTensor  *hx,
  const aclTensor  *inputBiasOptional,
  const aclTensor  *hiddenBiasOptional,
  aclTensor        *hyOut,
  aclTensor        *storageOut,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnThnnFusedGruCell(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnThnnFusedGruCellGetWorkspaceSize

- **Parameters**

  <table style="table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 320px">
  <col style="width: 250px">
  <col style="width: 120px">
  <col style="width: 140px">
  <col style="width: 140px">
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
      <td>inputGates (aclTensor*)</td>
      <td>Input</td>
      <td>Input-side gated pre-activation, corresponding to input_gates in the formula, split into three equal parts as gi_r, gi_z, and gi_n.</td>
      <td><ul><li>A null pointer cannot be passed. Empty tensors are supported.</li><li>The data type must be BFLOAT16, FLOAT16, or FLOAT and must be the same as all inputs and outputs.</li><li>The shape must be (B, 3H) and must be the same as that of hiddenGates.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>(B, 3H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hiddenGates (aclTensor*)</td>
      <td>Input</td>
      <td>Hidden-side gated pre-activation, corresponding to hidden_gates in the formula, split into three equal parts as gh_r, gh_z, and gh_n.</td>
      <td><ul><li>A null pointer cannot be passed. Empty tensors are supported.</li><li>The data type is consistent with inputGates.</li><li>The shape must be the same as that of inputGates.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>(B, 3H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hx (aclTensor*)</td>
      <td>Input</td>
      <td>Previous hidden state, corresponding to hx in the formula.</td>
      <td><ul><li>A null pointer cannot be passed. Empty tensors are supported.</li><li>The data type is consistent with inputGates.</li><li>The shape must be (B, H) and satisfy inputGates.shape[1] == 3 × H.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>(B, H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>inputBiasOptional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Input-side bias, corresponding to b1_r, b1_z, and b1_n in the formula.</td>
      <td><ul><li>Optional input. Passing a null pointer means it is omitted, which is equivalent to an all-zero bias.</li><li>When not empty, the data type is consistent with inputGates.</li><li>When not empty, the shape must be (3H,).</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>(3H,)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hiddenBiasOptional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Hidden-side bias, corresponding to b2_r, b2_z, and b2_n in the formula.</td>
      <td><ul><li>Optional input. Passing a null pointer means it is omitted, which is equivalent to an all-zero bias.</li><li>When not empty, the data type is consistent with inputGates.</li><li>When not empty, the shape must be (3H,) and the same size as inputBiasOptional.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>(3H,)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hyOut (aclTensor*)</td>
      <td>Output</td>
      <td>New hidden state, corresponding to hy in the formula.</td>
      <td><ul><li>A null pointer cannot be passed. Empty tensors are supported (when the input is an empty tensor, the output is an empty tensor).</li><li>The data type is consistent with the input.</li><li>The shape must be (B, H), the same as hx.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>(B, H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>storageOut (aclTensor*)</td>
      <td>Output</td>
      <td>Intermediate quantity reused in backward, corresponding to storage in the formula.</td>
      <td><ul><li>A null pointer cannot be passed. Empty tensors are supported (when the input is an empty tensor, the output is an empty tensor).</li><li>The data type is consistent with the input.</li><li>The shape must be (B, 5H).</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>(B, 5H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be requested on the Device.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **Return value**

  aclnnStatus: the return status code.

  The first-phase API completes the input validation and reports an error in the following scenarios:

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Value</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>A null pointer exists in inputGates, hiddenGates, hx, hyOut, storageOut, or executor.</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>The data type of an input is outside the supported range, for example, the data type is not one of BFLOAT16, FLOAT16, and FLOAT, or the data types of the tensors are inconsistent.</td>
    </tr>
    <tr>
      <td>The rank of an input shape does not meet the constraint, for example, the rank of the gate matrix, hx, hyOut, or storageOut is not equal to 2, or the rank of a bias is not equal to 1.</td>
    </tr>
    <tr>
      <td>The shapes of the gate matrices (inputGates and hiddenGates) are invalid: they must be identical and equal to (B, 3H) derived from hx, that is, dimension 0 equals dimension 0 of hx and dimension 1 equals 3 × dimension 1 of hx.</td>
    </tr>
    <tr>
      <td>The shape of an output tensor is invalid: the shape of hyOut is not (B, H) (the same as hx), or the shape of storageOut is not (B, 5H).</td>
    </tr>
    <tr>
      <td>The number of elements of a bias (inputBiasOptional and hiddenBiasOptional) is not equal to 3H when it is not empty.</td>
    </tr>
    <tr>
      <td>The data format of an input or output is not ND.</td>
    </tr>
  </tbody></table>

## aclnnThnnFusedGruCell

- **Parameters**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr><th>Parameter</th><th>Input/Output</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace</td><td>Input</td><td>Memory address of the workspace requested on the Device.</td></tr>
    <tr><td>workspaceSize</td><td>Input</td><td>Workspace size requested on the Device, obtained from the first-phase API aclnnThnnFusedGruCellGetWorkspaceSize.</td></tr>
    <tr><td>executor</td><td>Input</td><td>Op executor, which contains the operator computation process.</td></tr>
    <tr><td>stream</td><td>Input</td><td>Stream that specifies the execution task.</td></tr>
  </tbody></table>

- **Return value**

  aclnnStatus: the return status code.

## Constraints

- Deterministic computation: aclnnThnnFusedGruCell is a deterministic implementation by default.
- The data types of the inputs and outputs must be consistent, and only BFLOAT16, FLOAT16, and FLOAT are supported. Cross-data-type combinations are not supported, and other data types such as DOUBLE and INT64 are not supported.
- The shapes of inputGates and hiddenGates must be the same and must be (B, 3H). The shape of hx is (B, H), and inputGates.shape[1] == 3 × hx.shape[1] must be satisfied. When inputBiasOptional and hiddenBiasOptional are not empty, their shapes are (3H,) and both are the same size.
- The data formats of the inputs and outputs support only ND.
- B=0 or H=0 (empty tensors with numel=0) is a valid input, and an empty output is returned directly.
- Inputs support non-contiguous tensors (automatically made contiguous by the framework). Outputs support non-contiguous tensors (after the internal computation of the operator is completed, the framework automatically copies and writes back according to the output layout).

## Examples

The example code is as follows. The example is the scenario of FLOAT input with the optional bias passed as null pointers. The calling method for other data types and non-empty bias scenarios is the same.

```cpp
#include <cstdint>
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_thnn_fused_gru_cell.h"

#define CHECK_ACL(call)                                                          \
    do {                                                                         \
        aclError aclRet = (call);                                                \
        if (aclRet != ACL_SUCCESS) {                                             \
            fprintf(stderr, "ACL error %d at file %s line %d\n",                 \
                    aclRet, __FILE__, __LINE__);                                 \
            return 1;                                                            \
        }                                                                        \
    } while (0)

#define CHECK_ACLNN(call)                                                        \
    do {                                                                         \
        aclnnStatus aclnnRet = (call);                                           \
        if (aclnnRet != OK) {                                                    \
            fprintf(stderr, "ACLNN error %d at file %s line %d\n",               \
                    aclnnRet, __FILE__, __LINE__);                               \
            return 1;                                                            \
        }                                                                        \
    } while (0)

int main()
{
    // 1. Initialize the device and the stream.
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // 2. Construct the inputs and outputs: B=4, H=8, and the data type is FLOAT.
    //    The shape of the gate matrices is (B, 3H), the hidden state is (B, H), and storage is (B, 5H).
    constexpr int64_t B = 4;
    constexpr int64_t H = 8;
    constexpr int64_t threeH = 3 * H;
    constexpr int64_t fiveH = 5 * H;
    const int64_t gateNum = B * threeH;
    const int64_t hNum = B * H;
    const int64_t stNum = B * fiveH;
    const size_t gateBytes = static_cast<size_t>(gateNum) * sizeof(float);
    const size_t hBytes = static_cast<size_t>(hNum) * sizeof(float);
    const size_t stBytes = static_cast<size_t>(stNum) * sizeof(float);

    std::vector<float> inputGatesHost(static_cast<size_t>(gateNum), 0.1f);
    std::vector<float> hiddenGatesHost(static_cast<size_t>(gateNum), 0.2f);
    std::vector<float> hxHost(static_cast<size_t>(hNum), 0.3f);
    std::vector<float> hyHost(static_cast<size_t>(hNum), 0.0f);
    std::vector<float> stHost(static_cast<size_t>(stNum), 0.0f);

    // 3. Request input and output memory on the Device and copy the inputs to the Device.
    void *devInputGates = nullptr;
    void *devHiddenGates = nullptr;
    void *devHx = nullptr;
    void *devHy = nullptr;
    void *devStorage = nullptr;
    CHECK_ACL(aclrtMalloc(&devInputGates, gateBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devHiddenGates, gateBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devHx, hBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devHy, hBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devStorage, stBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(devInputGates, gateBytes, inputGatesHost.data(),
                          gateBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devHiddenGates, gateBytes, hiddenGatesHost.data(),
                          gateBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devHx, hBytes, hxHost.data(), hBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // 4. Construct the aclTensor descriptors. The optional bias is passed as a null pointer to indicate omission (equivalent to an all-zero bias).
    const int64_t gateDims[2] = {B, threeH};
    const int64_t gateStrides[2] = {threeH, 1};
    const int64_t hxDims[2] = {B, H};
    const int64_t hxStrides[2] = {H, 1};
    const int64_t stDims[2] = {B, fiveH};
    const int64_t stStrides[2] = {fiveH, 1};

    aclTensor *inputGates = aclCreateTensor(gateDims, 2, ACL_FLOAT, gateStrides, 0,
                                            ACL_FORMAT_ND, gateDims, 2, devInputGates);
    aclTensor *hiddenGates = aclCreateTensor(gateDims, 2, ACL_FLOAT, gateStrides, 0,
                                             ACL_FORMAT_ND, gateDims, 2, devHiddenGates);
    aclTensor *hx = aclCreateTensor(hxDims, 2, ACL_FLOAT, hxStrides, 0,
                                    ACL_FORMAT_ND, hxDims, 2, devHx);
    aclTensor *inputBiasOptional = nullptr;
    aclTensor *hiddenBiasOptional = nullptr;
    aclTensor *hyOut = aclCreateTensor(hxDims, 2, ACL_FLOAT, hxStrides, 0,
                                    ACL_FORMAT_ND, hxDims, 2, devHy);
    aclTensor *storageOut = aclCreateTensor(stDims, 2, ACL_FLOAT, stStrides, 0,
                                          ACL_FORMAT_ND, stDims, 2, devStorage);

    // 5. First-phase API: obtain the workspace size and executor required for computation.
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    CHECK_ACLNN(aclnnThnnFusedGruCellGetWorkspaceSize(inputGates, hiddenGates, hx,
                                                      inputBiasOptional, hiddenBiasOptional,
                                                      hyOut, storageOut, &workspaceSize,
                                                      &executor));

    // 6. Request workspace memory as needed, and call the second-phase API to execute the computation.
    void *workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    CHECK_ACLNN(aclnnThnnFusedGruCell(workspace, workspaceSize, executor, stream));

    // 7. Synchronize the stream and copy the computation results back to the host.
    CHECK_ACL(aclrtSynchronizeStream(stream));
    CHECK_ACL(aclrtMemcpy(hyHost.data(), hBytes, devHy, hBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(stHost.data(), stBytes, devStorage, stBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    printf("hyOut[0] = %f\n", hyHost[0]);

    // 8. Release the requested resources.
    if (workspace != nullptr) {
        CHECK_ACL(aclrtFree(workspace));
    }
    CHECK_ACLNN(aclDestroyTensor(storageOut));
    CHECK_ACLNN(aclDestroyTensor(hyOut));
    CHECK_ACLNN(aclDestroyTensor(hx));
    CHECK_ACLNN(aclDestroyTensor(hiddenGates));
    CHECK_ACLNN(aclDestroyTensor(inputGates));
    CHECK_ACL(aclrtFree(devStorage));
    CHECK_ACL(aclrtFree(devHy));
    CHECK_ACL(aclrtFree(devHx));
    CHECK_ACL(aclrtFree(devHiddenGates));
    CHECK_ACL(aclrtFree(devInputGates));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(0));
    CHECK_ACL(aclFinalize());
    return 0;
}
```
