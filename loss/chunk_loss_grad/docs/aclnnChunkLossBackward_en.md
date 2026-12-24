# aclnnChunkLossBackward

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:05:44.685Z pushedAt=2026-11-25T07:56:35.387Z nl=2 -->

## Applicable Products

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

- Description: Computes the gradient of the projection weight in ChunkLoss. Based on the hidden state hidden, the projection weight weight, the labels labels, and the Softmax statistics saved in the forward pass, it recomputes the vocabulary scores and outputs gradWeightOut after normalization and upstream gradient scaling.
- Formula:

  First, recompute the vocabulary score of each token:

  $$
  \ell_{ij}=\sum_{k=0}^{H-1}h_{ik}W_{jk}
  $$

  Perform Softmax normalization using the per-token maximum value saved in the forward pass and the exponential sum after subtracting the maximum value:

  $$
  m_i=\max_{0\le j<V}\ell_{ij},\qquad
  s_i=\sum_{j=0}^{V-1}\exp(\ell_{ij}-m_i),\qquad
  p_{ij}=\frac{\exp(\ell_{ij}-m_i)}{s_i}
  $$

  Compute the gradient of the cross-entropy with respect to the vocabulary scores. The entire row corresponding to an ignored label has a gradient of 0:

  $$
  g_{ij}=\begin{cases}
  0,&y_i=\mathrm{ignoreIndex}\\
  \alpha\left(p_{ij}-\mathbf{1}[j=y_i]\right),&y_i\ne\mathrm{ignoreIndex}
  \end{cases}
  $$

  Reduce along the token dimension and output the weight gradient after upstream gradient scaling:

  $$
  D_{jk}=q\sum_{i=0}^{N-1}g_{ij}h_{ik}
  $$

  Here, $h$ indicates hidden, $W$ indicates weight, $y$ indicates labels, $\alpha$ indicates alpha, $m$ indicates softmaxMax, $s$ indicates softmaxSum, $q$ indicates the unique element in gradOutput, and $D$ indicates gradWeightOut.

  - $N$, $H$, and $V$ are the token count, hidden dimension, and vocabulary size, respectively.
  - $\ell$, $p$, and $g$ are the recomputed score, probability, and score gradient, respectively. They are not output by the API.
  - $\mathbf{1}[j=y_i]$ is the indicator function. It is 1 when $j=y_i$ and 0 otherwise.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the `aclnnChunkLossBackwardGetWorkspaceSize` API to obtain the workspace size required for computation and the executor that includes the operator computation flow. Then call the `aclnnChunkLossBackward` API to execute the computation.

```cpp
aclnnStatus aclnnChunkLossBackwardGetWorkspaceSize(
  const aclTensor *gradOutput,
  const aclTensor *hidden,
  const aclTensor *weight,
  const aclTensor *labels,
  const aclTensor *softmaxMax,
  const aclTensor *softmaxSum,
  double           alpha,
  int64_t          ignoreIndex,
  aclTensor       *gradWeightOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnChunkLossBackward(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnChunkLossBackwardGetWorkspaceSize

- **Parameters**

  <table style="table-layout: fixed; width: 1500px">
  <colgroup>
    <col style="width: 220px">
    <col style="width: 80px">
    <col style="width: 200px">
    <col style="width: 350px">
    <col style="width: 180px">
    <col style="width: 70px">
    <col style="width: 150px">
    <col style="width: 150px">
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
      <td>gradOutput (const aclTensor*)</td>
      <td>Input</td>
      <td>Upstream gradient of the loss, corresponding to q in the corresponding formula.</td>
      <td>
        <ul>
          <li>Does not support an empty tensor.</li>
          <li>Must be a one-dimensional single-element tensor. A zero-dimensional tensor or per-token broadcasting is not supported.</li>
          <li>The element must be a finite value and can be positive, negative, or zero. Pass in 1 when computing the gradient of the current loss alone.</li>
        </ul>
      </td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>[1]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hidden (const aclTensor*)</td>
      <td>Input</td>
      <td>Hidden state, corresponding to h in the corresponding formula.</td>
      <td>
        <ul>
          <li>Does not support an empty tensor.</li>
          <li>The data type is consistent with weight and gradWeightOut.</li>
        </ul>
      </td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>[N,H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weight (const aclTensor*)</td>
      <td>Input</td>
      <td>Projection weight, corresponding to W in the corresponding formula.</td>
      <td>
        <ul>
          <li>Does not support an empty tensor.</li>
          <li>The second dimension is consistent with the second dimension of hidden.</li>
        </ul>
      </td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>[V,H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>labels (const aclTensor*)</td>
      <td>Input</td>
      <td>Target class index of each token, corresponding to y in the corresponding formula.</td>
      <td>
        <ul>
          <li>Does not support an empty tensor.</li>
          <li>Non-ignoreIndex entries must satisfy 0≤labels[i]&lt;V.</li>
        </ul>
      </td>
      <td>INT64</td>
      <td>ND</td>
      <td>[N]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>softmaxMax (const aclTensor*)</td>
      <td>Input</td>
      <td>Per-token maximum vocabulary score saved in the forward pass, corresponding to m in the corresponding formula.</td>
      <td>
        <ul>
          <li>Does not support an empty tensor.</li>
          <li>Must be a finite value and must be used together with softmaxSum.</li>
        </ul>
      </td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>[N]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>softmaxSum (const aclTensor*)</td>
      <td>Input</td>
      <td>Per-token stabilized exponential sum saved in the forward pass, corresponding to s in the corresponding formula.</td>
      <td>
        <ul>
          <li>Does not support an empty tensor.</li>
          <li>Must be a finite positive value. logsumexp or an exponential sum without subtracting the maximum value is not accepted.</li>
        </ul>
      </td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>[N]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>alpha (double)</td>
      <td>Input</td>
      <td>Normalization multiplier of loss, corresponding to α in the formula.</td>
      <td>
        <ul>
          <li>Must be a finite number, greater than 0, and no greater than the maximum finite value of FLOAT32. The value converted to FLOAT32 is used in computation.</li>
          <li>Must be the same as the alpha passed to the forward API. For sum reduction, 1.0 is recommended; for mean reduction, it is usually the reciprocal of the number of valid tokens. Tokens whose label equals ignoreIndex are not counted as valid tokens.</li>
          <li>If gradOutput already contains the required reduction ratio, 1.0 is recommended.</li>
        </ul>
      </td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ignoreIndex (int64_t)</td>
      <td>Input</td>
      <td>The value in labels to be ignored, corresponding to ignoreIndex in the formula.</td>
      <td>
        <ul>
          <li>Labels equal to this value do not contribute to the weight gradient. The caller must pass it in explicitly (commonly -100).</li>
          <li>It must be consistent with the value used in the forward computation.</li>
        </ul>
      </td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradWeightOut (aclTensor*)</td>
      <td>Output</td>
      <td>Weight gradient after normalization and upstream gradient scaling, corresponding to D in the corresponding formula.</td>
      <td>
        <ul>
          <li>Does not support an empty tensor. Must be pre-allocated by the caller.</li>
          <li>The shape and data type are consistent with weight.</li>
          <li>Use a separate aclTensor object for gradWeightOut. Do not reuse any input aclTensor object.</li>
        </ul>
      </td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>[V,H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size requested by the Device side, in bytes.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the executor that includes the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>
- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

<table style="table-layout: fixed; width: 1000px">
<colgroup><col style="width: 260px"><col style="width: 100px"><col style="width: 640px"></colgroup>
<thead><tr><th>Return Value</th><th>Error Code</th><th>Description</th></tr></thead>
<tbody>
<tr><td>ACLNN_ERR_PARAM_NULLPTR</td><td>161001</td><td>Any mandatory tensor parameter, workspaceSize, or executor is a null pointer.</td></tr>
<tr><td rowspan="7">ACLNN_ERR_PARAM_INVALID</td><td rowspan="7">161002</td><td>The data type of hidden, weight, labels, softmaxMax, softmaxSum, gradOutput, or gradWeightOut is not within the supported range.</td></tr>
<tr><td>The data format of hidden, weight, labels, softmaxMax, softmaxSum, gradOutput, or gradWeightOut is not within the supported range.</td></tr>
<tr><td>The shape of hidden, weight, labels, softmaxMax, softmaxSum, gradOutput, or gradWeightOut is not within the supported range.</td></tr>
<tr><td>The data types of hidden, weight, and gradWeightOut are inconsistent.</td></tr>
<tr><td>alpha is non-finite, non-positive, exceeds the maximum finite value of FLOAT32, or is 0 after conversion to FLOAT32.</td></tr>
<tr><td>gradWeightOut points to the same aclTensor object as an input tensor.</td></tr>
<tr><td>The current platform does not support this operator.</td></tr>
</tbody></table>



## aclnnChunkLossBackward

- **Parameters**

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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Workspace memory address requested by the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size requested by the Device side, obtained by the first-phase API aclnnChunkLossBackwardGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Operator executor that includes the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the task to execute.</td>
    </tr>
  </tbody>
  </table>
- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- All tensors are mandatory parameters and are located on the same device. The data types of `hidden`, `weight`, and `gradWeightOut` must be the same.
- N, H, and V are positive integers and do not exceed 2147483647. N×H and V×H do not exceed ⌊(2^63−1)/4⌋.
- When calling across chunks, each chunk uses the same `alpha`, and the caller accumulates the outputs of each call.
- Deterministic computation:

  - aclnnChunkLossBackward defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <cstdint>
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_chunk_loss_backward.h"

#define LOG_PRINT(...) std::printf(__VA_ARGS__)
#define CHECK_RET(cond, action) \
    do {                        \
        if (!(cond)) {          \
            action;             \
        }                       \
    } while (0)

struct Resources {
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    std::vector<aclTensor*> tensors;
    std::vector<void*> allocations;
    ~Resources()
    {
        if (stream != nullptr) {
            aclrtSynchronizeStream(stream);
        }
        for (auto tensor : tensors) {
            aclDestroyTensor(tensor);
        }
        for (auto address : allocations) {
            aclrtFree(address);
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (deviceSet) {
            aclrtResetDevice(0);
        }
        if (initialized) {
            aclFinalize();
        }
    }
};

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

bool Init(Resources& resources)
{
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, return false);
    resources.initialized = true;
    CHECK_RET(aclrtSetDevice(0) == ACL_SUCCESS, return false);
    resources.deviceSet = true;
    return aclrtCreateStream(&resources.stream) == ACL_SUCCESS;
}

template <typename T>
aclTensor* CreateAclTensor(const std::vector<T>& data, const std::vector<int64_t>& shape, aclDataType dtype,
                           Resources& resources, void** deviceAddress = nullptr)
{
    auto bytes = GetShapeSize(shape) * sizeof(T);
    void* address = nullptr;
    CHECK_RET(aclrtMalloc(&address, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, return nullptr);
    resources.allocations.push_back(address);
    CHECK_RET(aclrtMemcpy(address, bytes, data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
              return nullptr);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    auto tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                  shape.size(), address);
    if (tensor != nullptr) {
        resources.tensors.push_back(tensor);
    }
    if (deviceAddress != nullptr) {
        *deviceAddress = address;
    }
    return tensor;
}

int main()
{
    // 1. Initialize the device and stream. Resources are released uniformly on exit.
    Resources resources;
    CHECK_RET(Init(resources), LOG_PRINT("ACL initialization failed\n"); return 1);
    // 2. Construct an example with N=1, H=1, and V=2. uint16_t saves the raw bit representation of FLOAT16.
    auto hidden = CreateAclTensor<uint16_t>({0x3c00}, {1, 1}, ACL_FLOAT16, resources); // 1.0
    auto weight = CreateAclTensor<uint16_t>({0, 0}, {2, 1}, ACL_FLOAT16, resources);
    auto labels = CreateAclTensor<int64_t>({0}, {1}, ACL_INT64, resources);
    const double alpha = 1.0;
    // All logits are 0, so softmaxMax=0 and softmaxSum=exp(0)+exp(0)=2.
    auto softmaxMax = CreateAclTensor<float>({0.0f}, {1}, ACL_FLOAT, resources);
    auto softmaxSum = CreateAclTensor<float>({2.0f}, {1}, ACL_FLOAT, resources);
    auto gradOutput = CreateAclTensor<float>({1.0f}, {1}, ACL_FLOAT, resources);
    void* outputAddress = nullptr;
    auto output = CreateAclTensor<uint16_t>({0, 0}, {2, 1}, ACL_FLOAT16, resources, &outputAddress);
    CHECK_RET(hidden && weight && labels && softmaxMax && softmaxSum && gradOutput && output,
              LOG_PRINT("Tensor construction failed\n");
              return 1);
    // 3. Query the workspace and create the executor.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto status = aclnnChunkLossBackwardGetWorkspaceSize(gradOutput, hidden, weight, labels, softmaxMax, softmaxSum,
                                                         alpha, -100, output, &workspaceSize, &executor);
    CHECK_RET(status == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed: %d\n", status); return 1);
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, return 1);
        resources.allocations.push_back(workspace);
    }
    // 4. Execute asynchronously and wait for the result.
    status = aclnnChunkLossBackward(workspace, workspaceSize, executor, resources.stream);
    CHECK_RET(status == ACL_SUCCESS, LOG_PRINT("Backward failed: %d\n", status); return 1);
    CHECK_RET(aclrtSynchronizeStream(resources.stream) == ACL_SUCCESS, return 1);
    // 5. Copy the output. The expected FLOAT16 bit representation is [-0.5, 0.5], that is, [0xb800, 0x3800].
    uint16_t result[2] = {};
    CHECK_RET(
        aclrtMemcpy(result, sizeof(result), outputAddress, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
        return 1);
    LOG_PRINT("dW bits: [0x%04x, 0x%04x], expected [0xb800, 0x3800]\n", result[0], result[1]);
    return result[0] == 0xb800 && result[1] == 0x3800 ? 0 : 1;
}
```
