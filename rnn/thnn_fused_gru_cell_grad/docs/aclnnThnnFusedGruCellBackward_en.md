# aclnnThnnFusedGruCellBackward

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

- API functions: Completes the fused backward gradient computation of a single time step of the GRU (Gated Recurrent Unit). The upstream gradient `gradHy (B, H)` and the `storage (B, 5H)` saved by the forward `_thnn_fused_gru_cell` (the five H-wide planes `[r, z, n, hx, hn]` are stored in order within a row) are taken as input, and a single fused kernel computes 5 gradient outputs. It is aligned with PyTorch `aten::_thnn_fused_gru_cell_backward`.
- Computation formula:

  For each batch row $b \in [0, B)$ and hidden column $j \in [0, H)$, split five planes from the `storage` row ($h = H$):

  $$r_{b,j} = \mathrm{storage}_{b,\ j},\quad z_{b,j} = \mathrm{storage}_{b,\ h+j},\quad n_{b,j} = \mathrm{storage}_{b,\ 2h+j},\quad hx_{b,j} = \mathrm{storage}_{b,\ 3h+j},\quad hn_{b,j} = \mathrm{storage}_{b,\ 4h+j}$$

  Let $go_{b,j} = \mathrm{grad\_hy}_{b,j}$. The five gradient chains ($\sigma'(o)=o(1-o)$, $\tanh'(o)=1-o^2$):

  $$\mathrm{gin}_{b,j} = go_{b,j} \cdot (1 - z_{b,j}) \cdot (1 - n_{b,j}^2) \tag{tanh\_backward}$$

  $$\mathrm{gig}_{b,j} = go_{b,j} \cdot (hx_{b,j} - n_{b,j}) \cdot (1 - z_{b,j}) \cdot z_{b,j} \tag{sigmoid\_backward}$$

  $$\mathrm{grg}_{b,j} = \mathrm{gin}_{b,j} \cdot hn_{b,j} \cdot (1 - r_{b,j}) \cdot r_{b,j} \tag{sigmoid\_backward}$$

  $$\mathrm{ghn}_{b,j} = \mathrm{gin}_{b,j} \cdot r_{b,j}$$

  $$\mathrm{ghx}_{b,j} = go_{b,j} \cdot z_{b,j}$$

  Output concatenation ($\big\|$ indicates concatenation along dim=1) and reduction:

  $$\mathrm{grad\_input\_gates} = [\,\mathrm{grg} \;\big\|\; \mathrm{gig} \;\big\|\; \mathrm{gin}\,] \in \mathbb{R}^{B \times 3H}$$

  $$\mathrm{grad\_hidden\_gates} = [\,\mathrm{grg} \;\big\|\; \mathrm{gig} \;\big\|\; \mathrm{ghn}\,] \in \mathbb{R}^{B \times 3H}$$

  $$\mathrm{grad\_hx} = \mathrm{ghx} \in \mathbb{R}^{B \times H}$$

  $$\mathrm{grad\_input\_bias}_{k} = \sum_{b=0}^{B-1} \mathrm{grad\_input\_gates}_{b,k},\qquad \mathrm{grad\_hidden\_bias}_{k} = \sum_{b=0}^{B-1} \mathrm{grad\_hidden\_gates}_{b,k}$$

  When `hasBias = false`, the two bias outputs are empty tensors `(0,)`. In this case, the two slots can also be passed a null pointer (indicating that the output is not requested) or an arbitrary tensor (returned as is without reading or writing).

## Prototype

Each operator is a two-phase API. You must first call the "aclnnThnnFusedGruCellBackwardGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation process, and then call the "aclnnThnnFusedGruCellBackward" API to execute the computation.

```cpp
aclnnStatus aclnnThnnFusedGruCellBackwardGetWorkspaceSize(
  const aclTensor *gradHy,
  const aclTensor *storage,
  bool            hasBias,
  const aclTensor *gradInputGatesOut,
  const aclTensor *gradHiddenGatesOut,
  const aclTensor *gradHxOut,
  const aclTensor *gradInputBiasOutOptional,
  const aclTensor *gradHiddenBiasOutOptional,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnThnnFusedGruCellBackward(
  void          *workspace,
  uint64_t      workspaceSize,
  aclOpExecutor *executor,
  aclrtStream   stream)
```

## aclnnThnnFusedGruCellBackwardGetWorkspaceSize

- **Parameters**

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
      <th>Instructions</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Shape</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>gradHy (const aclTensor*)</td>
      <td>Input</td>
      <td>Upstream gradient ∂L/∂hy (the gradient of the forward output hy), corresponding to go in the computation formula.</td>
      <td><li>Empty tensors are supported.</li><li>The data type must be FLOAT, FLOAT16, or BFLOAT16, and consistent with the storage data type.</li><li>Non-contiguous tensors are supported (automatically normalized to contiguous by the framework before computation).</li></td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2, (B, H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>storage (const aclTensor*)</td>
      <td>Input</td>
      <td>The storage saved by the forward _thnn_fused_gru_cell, with the five H-wide planes [r, z, n, hx, hn] stored in order within a row, corresponding to r, z, n, hx, and hn in the computation formula.</td>
      <td><li>Empty tensors are supported.</li><li>The data type is consistent with gradHy.</li><li>The shape must satisfy the (B, 5H) constraint, that is, the second dimension is 5 times the second dimension (H) of gradHy, and the B dimension is consistent with gradHy.</li><li>Non-contiguous tensors are supported (automatically normalized to contiguous by the framework before computation).</li></td>
      <td>Consistent with gradHy.</td>
      <td>ND</td>
      <td>2, (B, 5H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hasBias (bool)</td>
      <td>Input</td>
      <td>Whether the forward input_bias is defined, corresponding to the has_bias attribute. When true, the two bias gradients (3H,) are output. When false, empty tensors (0,) are output.</td>
      <td>The value is true or false.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradInputGatesOut (const aclTensor*)</td>
      <td>Output</td>
      <td>Gradient of the input-side gate pre-activation, with the three segments [grg, gig, gin] concatenated within a row, corresponding to grad_input_gates in the computation formula.</td>
      <td><li>Empty tensors are supported.</li><li>The data type is consistent with gradHy.</li><li>The shape is (B, 3H).</li></td>
      <td>Consistent with gradHy.</td>
      <td>ND</td>
      <td>2, (B, 3H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradHiddenGatesOut (const aclTensor*)</td>
      <td>Output</td>
      <td>Gradient of the hidden-side gate pre-activation, with the three segments [grg, gig, ghn] concatenated within a row, corresponding to grad_hidden_gates in the computation formula.</td>
      <td><li>Empty tensors are supported.</li><li>The data type is consistent with gradHy.</li><li>The shape is (B, 3H).</li></td>
      <td>Consistent with gradHy.</td>
      <td>ND</td>
      <td>2, (B, 3H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradHxOut (const aclTensor*)</td>
      <td>Output</td>
      <td>Direct gradient of the hidden state, corresponding to grad_hx in the computation formula.</td>
      <td><li>Empty tensors are supported.</li><li>The data type is consistent with gradHy.</li><li>The shape is (B, H).</li></td>
      <td>Consistent with gradHy.</td>
      <td>ND</td>
      <td>2, (B, H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradInputBiasOutOptional (const aclTensor*)</td>
      <td>Output</td>
      <td>The reduction result of grad_input_gates along batch (axis 0), corresponding to grad_input_bias in the computation formula. When hasBias=false, it is an empty tensor (0,).</td>
      <td><li>When hasBias=true, it is required and cannot be a null pointer, and the shape is (3H,). When B=0, it is all zeros (3H,).</li><li>When hasBias=false, a null pointer (recommended, indicating that the output is not requested) or an arbitrary tensor (returned as is without reading or writing) can be passed. In tensor form, the shape is (0,).</li><li>The data type is consistent with gradHy.</li></td>
      <td>Consistent with gradHy.</td>
      <td>ND</td>
      <td>1, (3H,) or (0,)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradHiddenBiasOutOptional (const aclTensor*)</td>
      <td>Output</td>
      <td>The independent reduction result of grad_hidden_gates along batch (axis 0), corresponding to grad_hidden_bias in the computation formula. When hasBias=false, it is an empty tensor (0,).</td>
      <td><li>When hasBias=true, it is required and cannot be a null pointer, and the shape is (3H,). When B=0, it is all zeros (3H,).</li><li>When hasBias=false, a null pointer (recommended, indicating that the output is not requested) or an arbitrary tensor (returned as is without reading or writing) can be passed. In tensor form, the shape is (0,).</li><li>The data type is consistent with gradHy.</li></td>
      <td>Consistent with gradHy.</td>
      <td>ND</td>
      <td>1, (3H,) or (0,)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be requested on the Device.</td>
      <td>-</td>
      <td>UINT64</td>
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

    aclnnStatus: the return status code. For details, see aclnn Return Code.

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
      <td> ACLNN_ERR_PARAM_NULLPTR </td>
      <td> 161001 </td>
      <td>A null pointer exists in gradHy, storage, gradInputGatesOut, gradHiddenGatesOut, gradHxOut, workspaceSize, or executor, or when hasBias=true, a null pointer exists in gradInputBiasOutOptional or gradHiddenBiasOutOptional.</td>
    </tr>
    <tr>
      <td rowspan="7"> ACLNN_ERR_PARAM_INVALID </td>
      <td rowspan="7"> 161002 </td>
      <td>The data type of gradHy or storage is outside the supported range (only FLOAT, FLOAT16, and BFLOAT16 are supported).</td>
    </tr>
    <tr>
      <td>The data types of gradHy and storage are inconsistent.</td>
    </tr>
    <tr>
      <td>The number of dimensions of gradHy or storage is not 2.</td>
    </tr>
    <tr>
      <td>The shape of storage does not satisfy the (B, 5H) constraint (the B dimension is inconsistent with gradHy, or the second dimension is not 5*H).</td>
    </tr>
    <tr>
      <td>The output data type is inconsistent with gradHy (gradInputGatesOut, gradHiddenGatesOut, and gradHxOut are always checked; gradInputBiasOutOptional and gradHiddenBiasOutOptional are checked when hasBias=true).</td>
    </tr>
    <tr>
      <td>The output shape does not match the derived expectation (gradInputGatesOut and gradHiddenGatesOut expect (B, 3H), gradHxOut expects (B, H), and the two bias outputs expect (3H,) when hasBias=true).</td>
    </tr>
    <tr>
      <td>The current chip is not an Ascend 950PR&Ascend 950DT product (IsRegbase gating rejection: this operator supports only Ascend 950PR&Ascend 950DT products).</td>
    </tr>
    </tbody></table>

## aclnnThnnFusedGruCellBackward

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
            <tr><td>workspaceSize </td><td>Input</td><td>Workspace size requested on the Device, obtained from the first-phase API aclnnThnnFusedGruCellBackwardGetWorkspaceSize.</td></tr>
            <tr><td>executor</td><td>Input</td><td> Op executor, which contains the operator computation process.</td></tr>
            <tr><td>stream </td><td>Input</td><td> Stream that specifies the execution task.</td></tr>
        </tbody>
    </table>

- **Return value**

  aclnnStatus: the return status code. For details, see aclnn Return Code.

## Constraints

- Deterministic computation: aclnnThnnFusedGruCellBackward is a deterministic implementation by default.

- Data types: the data types of gradHy and storage must be consistent, and only FLOAT, FLOAT16, and BFLOAT16 are supported. All output data types are consistent with gradHy.

- Data formats: ND is recommended. The API does not validate the tensor format attribute; non-ND formats are processed as ND data layout.

- Dimension constraints: gradHy and storage must be 2D, and the shape of storage must satisfy (B, 5H), that is, the second dimension of storage is 5 times the second dimension (H) of gradHy, and the B dimension is consistent with gradHy.

- Non-contiguous tensors: both inputs and outputs support non-contiguous tensors. The inputs are normalized to a contiguous buffer by Contiguous before being handed to the kernel for computation. The outputs are scattered and written back by ViewCopy according to the view provided by the user (empty outputs are skipped as no-ops).

- Empty tensors: empty tensor inputs are supported. B=0 (empty batch) or H=0 (empty hidden) is a valid degenerate case. The gate gradients and gradHx outputs are empty. When hasBias=true and B=0, the two bias outputs are all zeros (3H,). When hasBias=false, the two bias outputs are empty tensors (0,) (in this form, the two slots can also be passed a null pointer or an arbitrary tensor, which is returned as is without reading or writing).

- <term>Ascend 950PR&950DT products</term>: only this product model is supported, and other products are not supported.

## Examples

The example code is as follows for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <cstdint>
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnn_thnn_fused_gru_cell_backward.h"

#define CHECK_ACL(x)                                                          \
    do {                                                                      \
        aclError __ret = (x);                                                 \
        if (__ret != ACL_SUCCESS) {                                           \
            fprintf(stderr, "ACL error %d at %s:%d\n", __ret, __FILE__, __LINE__); \
            return -1;                                                        \
        }                                                                     \
    } while (0)

#define CHECK_ACLNN(x)                                                        \
    do {                                                                      \
        aclnnStatus __ret = (x);                                              \
        if (__ret != 0) {                                                     \
            fprintf(stderr, "ACLNN error %d at %s:%d\n", __ret, __FILE__, __LINE__); \
            return -1;                                                        \
        }                                                                     \
    } while (0)

int main() {
    // 1. device/stream initialization
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));
    CHECK_ACL(aclrtCreateStream(&stream));

    // 2. Construct the inputs and outputs.
    //    grad_hy (B, H) = (4, 8), storage (B, 5H) = (4, 40)
    //    grad_input_gates/grad_hidden_gates (B, 3H) = (4, 24)
    //    grad_hx (B, H) = (4, 8), bias (3H,) = (24,)
    int64_t B = 4, H = 8;
    int64_t gradHyDims[2] = {B, H};
    int64_t gradHyStrides[2] = {H, 1};
    int64_t storageDims[2] = {B, 5 * H};
    int64_t storageStrides[2] = {5 * H, 1};
    int64_t gatesDims[2] = {B, 3 * H};
    int64_t gatesStrides[2] = {3 * H, 1};
    int64_t biasDims[1] = {3 * H};
    int64_t biasStrides[1] = {1};
    size_t elemBytes = 4;  // FLOAT = 4 bytes

    void* devGradHy = nullptr;
    void* devStorage = nullptr;
    void* devGradInputGates = nullptr;
    void* devGradHiddenGates = nullptr;
    void* devGradHx = nullptr;
    void* devGradInputBias = nullptr;
    void* devGradHiddenBias = nullptr;
    CHECK_ACL(aclrtMalloc(&devGradHy, B * H * elemBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devStorage, B * 5 * H * elemBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devGradInputGates, B * 3 * H * elemBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devGradHiddenGates, B * 3 * H * elemBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devGradHx, B * H * elemBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devGradInputBias, 3 * H * elemBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devGradHiddenBias, 3 * H * elemBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    // Clear the inputs (fill in real data in actual use).
    CHECK_ACL(aclrtMemset(devGradHy, B * H * elemBytes, 0, B * H * elemBytes));
    CHECK_ACL(aclrtMemset(devStorage, B * 5 * H * elemBytes, 0, B * 5 * H * elemBytes));

    // Create aclTensor descriptors (2D/1D contiguous ND layout).
    aclTensor* gradHy = aclCreateTensor(gradHyDims, 2, ACL_FLOAT, gradHyStrides, 0,
                                        ACL_FORMAT_ND, gradHyDims, 2, devGradHy);
    aclTensor* storage = aclCreateTensor(storageDims, 2, ACL_FLOAT, storageStrides, 0,
                                         ACL_FORMAT_ND, storageDims, 2, devStorage);
    aclTensor* gradInputGates = aclCreateTensor(gatesDims, 2, ACL_FLOAT, gatesStrides, 0,
                                                ACL_FORMAT_ND, gatesDims, 2, devGradInputGates);
    aclTensor* gradHiddenGates = aclCreateTensor(gatesDims, 2, ACL_FLOAT, gatesStrides, 0,
                                                 ACL_FORMAT_ND, gatesDims, 2, devGradHiddenGates);
    aclTensor* gradHx = aclCreateTensor(gradHyDims, 2, ACL_FLOAT, gradHyStrides, 0,
                                        ACL_FORMAT_ND, gradHyDims, 2, devGradHx);
    aclTensor* gradInputBias = aclCreateTensor(biasDims, 1, ACL_FLOAT, biasStrides, 0,
                                               ACL_FORMAT_ND, biasDims, 1, devGradInputBias);
    aclTensor* gradHiddenBias = aclCreateTensor(biasDims, 1, ACL_FLOAT, biasStrides, 0,
                                                ACL_FORMAT_ND, biasDims, 1, devGradHiddenBias);

    // 3. Call the first-phase API to obtain the workspace size and executor.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CHECK_ACLNN(aclnnThnnFusedGruCellBackwardGetWorkspaceSize(
        gradHy, storage, true, gradInputGates, gradHiddenGates, gradHx,
        gradInputBias, gradHiddenBias, &workspaceSize, &executor));

    // Request device memory based on workspaceSize.
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // 4. Call the second-phase API to execute the computation.
    CHECK_ACLNN(aclnnThnnFusedGruCellBackward(workspace, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // 5. Release the resources.
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclDestroyTensor(gradHy);
    aclDestroyTensor(storage);
    aclDestroyTensor(gradInputGates);
    aclDestroyTensor(gradHiddenGates);
    aclDestroyTensor(gradHx);
    aclDestroyTensor(gradInputBias);
    aclDestroyTensor(gradHiddenBias);
    aclrtFree(devGradHy);
    aclrtFree(devStorage);
    aclrtFree(devGradInputGates);
    aclrtFree(devGradHiddenGates);
    aclrtFree(devGradHx);
    aclrtFree(devGradInputBias);
    aclrtFree(devGradHiddenBias);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
