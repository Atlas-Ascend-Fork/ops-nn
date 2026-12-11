# aclnnThnnFusedGruCellBackward

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:41:12.537Z pushedAt=2026-11-25T07:56:35.677Z nl=2 -->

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

## Function

- API function: completes the fused backward gradient computation of a single GRU (gated recurrent unit) time step. It takes the upstream gradient `gradHy (B, H)` and the `storage (B, 5H)` saved by the forward `_thnn_fused_gru_cell` (stored inline in row-major order as five H-wide planes `[r, z, n, hx, hn]`), and computes five gradient outputs in a single kernel. It corresponds to PyTorch `aten::_thnn_fused_gru_cell_backward`.
- Formula:

  For each batch row $b \in [0, B)$ and hidden column $j \in [0, H)$, split five planes from the `storage` row ($h = H$):

  $$r_{b,j} = \mathrm{storage}_{b,\ j},\quad z_{b,j} = \mathrm{storage}_{b,\ h+j},\quad n_{b,j} = \mathrm{storage}_{b,\ 2h+j},\quad hx_{b,j} = \mathrm{storage}_{b,\ 3h+j},\quad hn_{b,j} = \mathrm{storage}_{b,\ 4h+j}$$

  Let $go_{b,j} = \mathrm{grad\_hy}_{b,j}$, five gradient chains ($\sigma'(o)=o(1-o)$, $\tanh'(o)=1-o^2$):

  $$\mathrm{gin}_{b,j} = go_{b,j} \cdot (1 - z_{b,j}) \cdot (1 - n_{b,j}^2) \tag{tanh\_backward}$$

  $$\mathrm{gig}_{b,j} = go_{b,j} \cdot (hx_{b,j} - n_{b,j}) \cdot (1 - z_{b,j}) \cdot z_{b,j} \tag{sigmoid\_backward}$$

  $$\mathrm{grg}_{b,j} = \mathrm{gin}_{b,j} \cdot hn_{b,j} \cdot (1 - r_{b,j}) \cdot r_{b,j} \tag{sigmoid\_backward}$$

  $$\mathrm{ghn}_{b,j} = \mathrm{gin}_{b,j} \cdot r_{b,j}$$

  $$\mathrm{ghx}_{b,j} = go_{b,j} \cdot z_{b,j}$$

  Output concatenation ($\big\|$ denotes concatenation along dim=1) and reduction:

  $$\mathrm{grad\_input\_gates} = [\,\mathrm{grg} \;\big\|\; \mathrm{gig} \;\big\|\; \mathrm{gin}\,] \in \mathbb{R}^{B \times 3H}$$

  $$\mathrm{grad\_hidden\_gates} = [\,\mathrm{grg} \;\big\|\; \mathrm{gig} \;\big\|\; \mathrm{ghn}\,] \in \mathbb{R}^{B \times 3H}$$

  $$\mathrm{grad\_hx} = \mathrm{ghx} \in \mathbb{R}^{B \times H}$$

  $$\mathrm{grad\_input\_bias}_{k} = \sum_{b=0}^{B-1} \mathrm{grad\_input\_gates}_{b,k},\qquad \mathrm{grad\_hidden\_bias}_{k} = \sum_{b=0}^{B-1} \mathrm{grad\_hidden\_gates}_{b,k}$$

  When `hasBias = false`, the two bias outputs are empty tensors `(0,)`; in this case, both slots can also pass a null pointer (indicating that the output is not requested) or any tensor (returned as-is, neither read nor written).

## Prototype

Each operator uses a two-phase API. First call "aclnnThnnFusedGruCellBackwardGetWorkspaceSize" to obtain the workspace size required for computation and the executor that includes the operator computation flow. Then call "aclnnThnnFusedGruCellBackward" to perform the computation.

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
      <th>Instruction</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Dimension (shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>gradHy (const aclTensor*)</td>
      <td>Input</td>
      <td>Upstream gradient ∂L/∂hy (the gradient of the forward output hy), corresponding to go in the Formula.</td>
      <td><li>Supports empty tensors.</li><li>The data type must be FLOAT, FLOAT16, or BFLOAT16, consistent with the storage data type.</li><li>Supports non-contiguous tensors (the framework automatically normalizes to contiguous before computation).</li></td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2, (B, H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>storage (const aclTensor*)</td>
      <td>Input</td>
      <td>The storage saved by the forward _thnn_fused_gru_cell, stored inline in row-major order as five H-wide planes [r, z, n, hx, hn], corresponding to r, z, n, hx, hn in the Formula.</td>
      <td><li>Supports empty tensors.</li><li>The data type remains consistent with gradHy.</li><li>The shape must satisfy the (B, 5H) constraint, that is, the second dimension is 5 times the second dimension (H) of gradHy, and the B dimension is consistent with gradHy.</li><li>Supports non-contiguous tensors (the framework automatically normalizes to contiguous before computation).</li></td>
      <td>The data type remains consistent with gradHy.</td>
      <td>ND</td>
      <td>2, (B, 5H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hasBias (bool)</td>
      <td>Input</td>
      <td>Indicates whether the forward input_bias is defined, corresponding to the attribute has_bias. When true, outputs two bias gradients (3H,); when false, outputs empty tensors (0,).</td>
      <td>The value is true or false.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradInputGatesOut (const aclTensor*)</td>
      <td>Output</td>
      <td>The input-side gate pre-activation gradient, a three-segment concatenation of [grg, gig, gin] inline, corresponding to grad_input_gates in the Formula.</td>
      <td><li>Supports empty tensors.</li><li>The data type remains consistent with gradHy.</li><li>The shape is (B, 3H).</li></td>
      <td>The data type remains consistent with gradHy.</td>
      <td>ND</td>
      <td>2, (B, 3H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradHiddenGatesOut (const aclTensor*)</td>
      <td>Output</td>
      <td>The hidden-side gate pre-activation gradient, a three-segment concatenation of [grg, gig, ghn] inline, corresponding to grad_hidden_gates in the Formula.</td>
      <td><li>Supports empty tensors.</li><li>The data type remains consistent with gradHy.</li><li>The shape is (B, 3H).</li></td>
      <td>The data type remains consistent with gradHy.</td>
      <td>ND</td>
      <td>2, (B, 3H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradHxOut (const aclTensor*)</td>
      <td>Output</td>
      <td>The direct gradient of the hidden state, corresponding to grad_hx in the Formula.</td>
      <td><li>Supports empty tensors.</li><li>The data type remains consistent with gradHy.</li><li>The shape is (B, H).</li></td>
      <td>The data type remains consistent with gradHy.</td>
      <td>ND</td>
      <td>2, (B, H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradInputBiasOutOptional (const aclTensor*)</td>
      <td>Output</td>
      <td>The reduction result of grad_input_gates along batch (axis 0), corresponding to grad_input_bias in the Formula. When hasBias=false, it is an empty tensor (0,).</td>
      <td><li>When hasBias=true, it is required and cannot be a null pointer, with shape (3H,); when B=0, it is all zeros (3H,).</li><li>When hasBias=false, it can pass a null pointer (recommended, indicating that the output is not requested) or any tensor (returned as-is, neither read nor written); when the tensor shape is used, the shape is (0,).</li><li>The data type remains consistent with gradHy.</li></td>
      <td>The data type remains consistent with gradHy.</td>
      <td>ND</td>
      <td>1, (3H,) or (0,)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradHiddenBiasOutOptional (const aclTensor*)</td>
      <td>Output</td>
      <td>The independent reduction result of grad_hidden_gates along batch (axis 0), corresponding to grad_hidden_bias in the Formula. When hasBias=false, it is an empty tensor (0,).</td>
      <td><li>When hasBias=true, it is required and cannot be a null pointer, with shape (3H,); when B=0, it is all zeros (3H,).</li><li>When hasBias=false, it can pass a null pointer (recommended, indicating that the output is not requested) or any tensor (returned as-is, neither read nor written); when the tensor shape is used, the shape is (0,).</li><li>The data type remains consistent with gradHy.</li></td>
      <td>The data type remains consistent with gradHy.</td>
      <td>ND</td>
      <td>1, (3H,) or (0,)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be requested on the Device side.</td>
      <td>-</td>
      <td>UINT64</td>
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
  </tbody></table>

- **Return Value**

    aclnnStatus: return status code. For details, see aclnn return code.

    The first-phase API performs input parameter validation and returns an error in the following scenarios:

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
      <td>gradHy, storage, gradInputGatesOut, gradHiddenGatesOut, gradHxOut, workspaceSize, or executor contains a null pointer; or when hasBias=true, gradInputBiasOutOptional or gradHiddenBiasOutOptional contains a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="4"> ACLNN_ERR_PARAM_INVALID </td>
      <td rowspan="4"> 161002 </td>
      <td>The data type of gradHy or storage is not in the supported range (only FLOAT, FLOAT16, and BFLOAT16 are supported).</td>
    </tr>
    <tr>
      <td>The data type of gradHy and storage is inconsistent.</td>
    </tr>
    <tr>
      <td>The dimension of gradHy or storage is not 2.</td>
    </tr>
    <tr>
      <td>The shape of storage does not satisfy the (B, 5H) constraint (the B dimension is inconsistent with gradHy, or the second dimension is not 5*H).</td>
    </tr>
    <tr>
      <td> ACLNN_ERR_INNER </td>
      <td> 561000 </td>
      <td>The current chip is not of the ascend950 series (IsRegbase gate rejection: this operator only supports ascend950).</td>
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
            <tr><td>workspace</td><td>Input</td><td>The workspace memory address requested on the Device side.</td></tr>
            <tr><td>workspaceSize </td><td>Input</td><td>The workspace size requested on the Device side, obtained through the first-phase API aclnnThnnFusedGruCellBackwardGetWorkspaceSize.</td></tr>
            <tr><td>executor</td><td>Input</td><td> The op executor, which includes the operator computation flow. </td></tr>
            <tr><td>stream </td><td>Input</td><td> The Stream that specifies the task to execute. </td></tr>
        </tbody>
    </table>

- **Return Value**

  aclnnStatus: return status code. For details, see aclnn return code.

## Constraints

- Deterministic computation: aclnnThnnFusedGruCellBackward defaults to a deterministic implementation.

- Data type: the data type of gradHy and storage must be consistent, and only FLOAT, FLOAT16, and BFLOAT16 are supported. All output data types remain consistent with gradHy.

- Data format: input and output only support ND.

- Dimension constraint: gradHy and storage must be 2-dimensional, and the shape of storage must satisfy (B, 5H), that is, the second dimension of storage is 5 times the second dimension (H) of gradHy, and the B dimension is consistent with gradHy.

- Non-contiguous tensor: both input and output support non-contiguous tensors. Input is normalized to a contiguous buffer through Contiguous before being passed to the kernel for computation. Output is scattered back through ViewCopy according to the user-provided view (empty output is skipped as a no-op).

- Empty tensor: empty tensor input is supported. B=0 (empty batch) or H=0 (empty hidden) is a valid degenerate case. The gate gradients and gradHx output are empty. When hasBias=true and B=0, the two bias outputs are all zeros (3H,). When hasBias=false, the two bias outputs are empty tensors (0,) (in this shape, both slots can also pass a null pointer or any tensor, returned as-is, neither read nor written).

- <term>Ascend 950PR&950DT products</term>: only this product model is supported, and other products are not supported.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
// This example demonstrates the complete two-phase call flow of aclnnThnnFusedGruCellBackward.
// It constructs gradHy (4, 8), storage (4, 40), the gate-gradient outputs
// gradInputGates/gradHiddenGates (4, 24), gradHx (4, 8), and the bias outputs (24,).
// It first calls aclnnThnnFusedGruCellBackwardGetWorkspaceSize to obtain workspaceSize and executor,
// then calls aclnnThnnFusedGruCellBackward to execute the computation.
// Both calls are expected to return ACLNN_SUCCESS, and the output shapes match those constructed above.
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
    // 1. Initialize device/stream.
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));
    CHECK_ACL(aclrtCreateStream(&stream));

    // 2. Construct input and output.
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
    size_t elemBytes = 4;  // FLOAT = 4 Byte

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

    // Clear the input (fill in real data in actual use).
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

    // 4. Call the second-phase API to perform computation.
    CHECK_ACLNN(aclnnThnnFusedGruCellBackward(workspace, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // 5. Release resources.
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
