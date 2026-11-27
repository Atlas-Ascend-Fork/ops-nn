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

- API function: Performs gated fusion computation for a single GRU (Gated Recurrent Unit) time step. Inputs include two gate pre-activations (input-side and hidden-side), the previous hidden state, and two optional bias terms. One call produces the new hidden state hy and the intermediate storage reused in backward computation. It suits high-frequency single-step computation in step-by-step inference or training of recurrent neural networks.
- Formula: The gate pre-activations input_gates and hidden_gates are split into three equal parts along the last dimension in gate order [r, z, n]. This produces gi_r, gi_z, gi_n, and gh_r, gh_z, gh_n. The two bias terms are split into three equal parts in the same way, producing b1_r, b1_z, b1_n, and b2_r, b2_z, b2_n. They are broadcast along the batch dimension. hx is the previous hidden state.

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

- Formula variables: B is the batch dimension size, and H is the hidden dimension size. gi, gh, b1, and b2 are the segments of input_gates, hidden_gates, input_bias, and hidden_bias after each is split into three equal parts in gate order. hx is the previous hidden state, and hy is the new hidden state. storage is the intermediate quantity reused in backward computation. Its five segments [rg, zg, ng, hx, gh_n+b2_n] are concatenated along the last dimension, with H columns per segment. When input_bias and hidden_bias are omitted (a null pointer is passed), they are equivalent to all-zero biases.
- Precision: For FLOAT16 and BFLOAT16 inputs, sigmoid, tanh, and multiply-add computations are performed in float32 intermediate precision. The computation results are rounded back to the original data type. Output data types are the same as input data types.

## Prototype

Each operator uses a two-phase API. You must first call the "aclnnThnnFusedGruCellGetWorkspaceSize" API to obtain the workspace size required for the computation and the executor containing the computation flow. Then call the "aclnnThnnFusedGruCell" API to perform the computation.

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
      <th>Instruction</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Dimension (shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>inputGates (aclTensor*)</td>
      <td>Input</td>
      <td>Input-side gate pre-activation, corresponding to input_gates in the formula. After being split into three equal parts, it produces gi_r, gi_z, and gi_n.</td>
      <td><ul><li>You cannot pass a null pointer, and empty tensors are supported.</li><li>The data type must be BFLOAT16, FLOAT16, or FLOAT, and must be consistent with all inputs and outputs.</li><li>The shape must be (B, 3H), and must be consistent with hiddenGates.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>(B, 3H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hiddenGates (aclTensor*)</td>
      <td>Input</td>
      <td>Hidden-side gate pre-activation, corresponding to hidden_gates in the formula. After being split into three equal parts, it produces gh_r, gh_z, and gh_n.</td>
      <td><ul><li>You cannot pass a null pointer, and empty tensors are supported.</li><li>The data type must be consistent with inputGates.</li><li>The shape must be the same as inputGates.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>(B, 3H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hx (aclTensor*)</td>
      <td>Input</td>
      <td>Previous hidden state, corresponding to hx in the formula.</td>
      <td><ul><li>You cannot pass a null pointer, and empty tensors are supported.</li><li>The data type must be consistent with inputGates.</li><li>The shape must be (B, H), and must satisfy inputGates.shape[1] == 3 × H.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>(B, H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>inputBiasOptional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Input-side bias, corresponding to b1_r, b1_z, and b1_n in the formula.</td>
      <td><ul><li>This is an optional input. Passing a null pointer indicates that it is omitted, which is equivalent to an all-zero bias.</li><li>When not empty, the data type must be consistent with inputGates.</li><li>When not empty, the shape must be (3H,).</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>(3H,)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hiddenBiasOptional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Hidden-side bias, corresponding to b2_r, b2_z, and b2_n in the formula.</td>
      <td><ul><li>This is an optional input. Passing a null pointer indicates that it is omitted, which is equivalent to an all-zero bias.</li><li>When not empty, the data type must be consistent with inputGates.</li><li>When not empty, the shape must be (3H,), and its size must be the same as inputBiasOptional.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>(3H,)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hyOut (aclTensor*)</td>
      <td>Output</td>
      <td>New hidden state, corresponding to hy in the formula.</td>
      <td><ul><li>You cannot pass a null pointer, and empty tensors are supported (if the input is an empty tensor, the output is also an empty tensor).</li><li>The data type must be consistent with the input.</li><li>The shape must be (B, H), the same as hx.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>(B, H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>storageOut (aclTensor*)</td>
      <td>Output</td>
      <td>Intermediate quantity reused in backward computation, corresponding to storage in the formula.</td>
      <td><ul><li>You cannot pass a null pointer, and empty tensors are supported (if the input is an empty tensor, the output is also an empty tensor).</li><li>The data type must be consistent with the input.</li><li>The shape must be (B, 5H).</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>(B, 5H)</td>
      <td>√</td>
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

- **Return Value**

  aclnnStatus: Returns the status code.

  The first-phase API validates the input parameters and returns an error in the following scenarios:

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
      <td>inputGates, hiddenGates, hx, hyOut, storageOut, or executor is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>The data type of an input is not within the supported range, such as a data type other than BFLOAT16, FLOAT16, or FLOAT, or inconsistent data types among tensors.</td>
    </tr>
    <tr>
      <td>The rank of an input shape does not meet the constraints, such as a rank other than 2 for gate matrices, hx, hyOut, and storageOut, or a rank other than 1 for biases.</td>
    </tr>
    <tr>
      <td>The second dimension of the gate matrices (inputGates and hiddenGates) is not equal to 3H.</td>
    </tr>
    <tr>
      <td>When the biases (inputBiasOptional and hiddenBiasOptional) are not empty, their element count is not equal to 3H.</td>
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
    <tr><td>workspace</td><td>Input</td><td>Workspace memory address applied on the Device side.</td></tr>
    <tr><td>workspaceSize</td><td>Input</td><td>Workspace size applied on the Device side, obtained by the first-phase API aclnnThnnFusedGruCellGetWorkspaceSize.</td></tr>
    <tr><td>executor</td><td>Input</td><td>Executor of the op. Contains the operator computation flow.</td></tr>
    <tr><td>stream</td><td>Input</td><td>Specifies the Stream for executing tasks.</td></tr>
  </tbody></table>

- **Return Value**

  aclnnStatus: Returns the status code.

## Constraints

- Deterministic computation: aclnnThnnFusedGruCell defaults to a deterministic implementation.
- The data types of inputs and outputs must be consistent. Only BFLOAT16, FLOAT16, and FLOAT are supported. Cross-data-type combinations are not supported, and other data types such as DOUBLE and INT64 are not supported.
- The shapes of inputGates and hiddenGates must be the same and must be (B, 3H). The shape of hx must be (B, H), and it must satisfy inputGates.shape[1] == 3 × hx.shape[1]. When inputBiasOptional and hiddenBiasOptional are not empty, their shapes must be (3H,) and their sizes must be the same.
- The data formats of inputs and outputs support only ND.
- B=0 or H=0 (an empty tensor whose numel is 0) is a valid input, and an empty output is returned directly.
- Non-contiguous tensors are supported for inputs (the framework converts them to contiguous automatically). Non-contiguous tensors are also supported for outputs (after the internal computation completes, the framework copies the results back automatically according to the output layout).

## Examples

The sample code is as follows. This sample uses FLOAT inputs and passes a null pointer for the optional biases. The calling method is the same for other data types and for non-empty biases.

```cpp
#include <cstdint>
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnn_thnn_fused_gru_cell.h"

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
    // 1. Initialize the device and Stream.
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // 2. Construct inputs and outputs: B=4, H=8, and the data type is FLOAT;
    //    The gate matrix shape is (B, 3H), the hidden state shape is (B, H), and the storage shape is (B, 5H).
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

    // 3. Allocate input and output memory on the Device side, and copy the inputs to the Device.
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

    // 4. Construct aclTensor descriptors; pass a null pointer for the optional biases to omit them (equivalent to all-zero biases).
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

    // 5. First-phase API: obtain the workspace size and the executor required for the computation.
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    CHECK_ACLNN(aclnnThnnFusedGruCellGetWorkspaceSize(inputGates, hiddenGates, hx,
                                                      inputBiasOptional, hiddenBiasOptional,
                                                      hyOut, storageOut, &workspaceSize,
                                                      &executor));

    // 6. Allocate workspace memory as needed, and call the second-phase API to perform the computation.
    void *workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    CHECK_ACLNN(aclnnThnnFusedGruCell(workspace, workspaceSize, executor, stream));

    // 7. Synchronize the Stream, and copy the computation results back to the Host.
    CHECK_ACL(aclrtSynchronizeStream(stream));
    CHECK_ACL(aclrtMemcpy(hyHost.data(), hBytes, devHy, hBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(stHost.data(), stBytes, devStorage, stBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    printf("hyOut[0] = %f\n", hyHost[0]);

    // 8. Release the allocated resources.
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
