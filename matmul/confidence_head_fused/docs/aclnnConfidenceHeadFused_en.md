# aclnnConfidenceHeadFused

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:09:02.704Z pushedAt=2026-11-25T07:56:35.420Z nl=2 -->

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

- Description: logically concatenates hidden and the optional markovEmbOptional along the last dimension, performs matrix-vector multiplication with weight, adds the optional biasOptional, and then applies temperatureOptional scaling, optional truncation, and Sigmoid computation to output the confidence of each row. The data type of the matrix multiplication accumulation, post-processing, and output is FLOAT32.
- Formula:

  The following uses a three-dimensional input as an example; a two-dimensional input omits the batch subscript $b$. $K_1$ is the length of the last dimension of hidden; when markovEmbOptional is nullptr, $K_2=0$, otherwise $K_2$ is the length of its last dimension. The length of weight is $K_1+K_2$.

  1. After logical concatenation along the last dimension, compute the matrix-vector multiplication and add bias:

     $$
     z_{b,n}=\sum_{k=0}^{K_1-1}\mathrm{hidden}_{b,n,k}\,\mathrm{weight}_k
     +\sum_{k=0}^{K_2-1}\mathrm{markovEmbOptional}_{b,n,k}\,\mathrm{weight}_{K_1+k}+p_n
     $$

     When $K_2=0$, the second term is 0. When biasOptional is nullptr, $p_n=0$, otherwise $p_n=\mathrm{biasOptional}_n$, and it is shared across each batch.

  2. Scale by temperature to obtain the input of the exponent function:

     $$
     T=\begin{cases}
     1, & \mathrm{temperatureOptional}=\mathrm{nullptr}\text{ or }\mathrm{temperatureOptional}[0]=0,\\
     \mathrm{temperatureOptional}[0], & \text{ other cases},
     \end{cases}
     \qquad u_{b,n}=-\frac{z_{b,n}}{T}
     $$

  3. Process the lower limit first, then the upper limit, and finally compute Sigmoid:

     $$
     \begin{aligned}
     v_{b,n}&=\begin{cases}u_{b,n},&L=-C,\\\max(u_{b,n},L),&L\ne-C,\end{cases}\\
     w_{b,n}&=\begin{cases}v_{b,n},&H=C,\\\min(v_{b,n},H),&H\ne C,\end{cases}\\
     \mathrm{out}_{b,n}&=\frac{1}{1+\exp(w_{b,n})}
     \end{aligned}
     $$

     $C=\operatorname{FP32}(\mathrm{INT32\_MAX})=2147483648.0$. When clampLowOptional is nullptr, $L=-C$, otherwise $L$ is its FLOAT32 value; when clampHighOptional is nullptr, $H=C$, otherwise $H$ is its FLOAT32 value. Explicitly passing in the agreed value also skips the corresponding truncation.

     If both bounds are active and $L>H$, the clamped value is $H$ unless $u_{b,n}$ is NaN.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnConfidenceHeadFusedGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that includes the operator computation process, and then call the "aclnnConfidenceHeadFused" API to execute the computation.

```cpp
aclnnStatus aclnnConfidenceHeadFusedGetWorkspaceSize(
  const aclTensor *hidden,
  const aclTensor *weight,
  const aclTensor *markovEmbOptional,
  const aclTensor *temperatureOptional,
  const aclTensor *biasOptional,
  const aclScalar *clampLowOptional,
  const aclScalar *clampHighOptional,
  const aclTensor *out,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnConfidenceHeadFused(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

When calling the API, explicitly pass in all parameters; when an optional input is not used, pass in nullptr at the corresponding position.

## aclnnConfidenceHeadFusedGetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
    <col style="width: 170px">
    <col style="width: 120px">
    <col style="width: 300px">
    <col style="width: 330px">
    <col style="width: 212px">
    <col style="width: 100px">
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
        <th>Dimension</th>
        <th>Non-contiguous</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>hidden</td>
        <td>Input</td>
        <td>Feature to be projected, corresponding to hidden in the formula.</td>
        <td><li>Mandatory, with shape [N,K1] or [B,N,K1].</li></td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
        <td>2, 3</td>
        <td>√</td>
      </tr>
      <tr>
        <td>weight</td>
        <td>Input</td>
        <td>Projection weight shared by all rows, corresponding to weight in the formula.</td>
        <td><li>Mandatory, with shape [K1+K2], and the data type is consistent with hidden.</li></td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>markovEmbOptional</td>
        <td>Input</td>
        <td>Optional Markov feature, corresponding to markovEmbOptional in the formula.</td>
        <td><li>Optional parameter. When nullptr is passed in, the Markov feature is not concatenated and K2=0; when non-empty, the shape is [N,K2] or [B,N,K2], and the rank, leading dimension, and data type are consistent with hidden.</li></td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
        <td>2, 3</td>
        <td>√</td>
      </tr>
      <tr>
        <td>temperatureOptional</td>
        <td>Input</td>
        <td>Temperature coefficient, used to determine the effective temperature T in the formula.</td>
        <td><li>Optional parameter. When non-empty, it is a [1] Tensor; when nullptr is passed in or the current value is +0/-0, computation uses temperature 1; for other values (including negative values), the current value is used and the input Tensor is not modified.</li></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>biasOptional</td>
        <td>Input</td>
        <td>Bias added along the N dimension, used to determine p_n in the formula.</td>
        <td><li>Optional parameter. When nullptr is passed in, no bias is added; when non-empty, the shape is [N], and the same n uses the same biasOptional[n] in each batch. When N&gt;1, [1] broadcasting is not accepted.</li></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>clampLowOptional</td>
        <td>Input</td>
        <td>Lower limit of the truncation of the exponent input, corresponding to L in the formula.</td>
        <td><li>Optional parameter. When a null pointer is passed in, no lower-limit truncation is performed; the input value must be convertible to FLOAT32, and when the value after conversion equals -2147483648.0, no lower-limit truncation is performed either.</li></td>
        <td>aclScalar</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>clampHighOptional</td>
        <td>Input</td>
        <td>Upper limit of the truncation of the exponent input, corresponding to H in the formula.</td>
        <td><li>Optional parameter. When a null pointer is passed in, no upper-limit truncation is performed; the input value must be convertible to FLOAT32, and when the value after conversion equals 2147483648.0, no upper-limit truncation is performed either.</li></td>
        <td>aclScalar</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>Output</td>
        <td>Confidence of each row, corresponding to out in the formula.</td>
        <td><li>Mandatory; created by the caller, with shape [N] or [B,N], consistent with the leading dimension of hidden.</li></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1, 2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>Output</td>
        <td>Returns the workspace size that the user needs to allocate on the Device side.</td>
        <td>Mandatory output pointer.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>Output</td>
        <td>Returns the op executor, which includes the operator computation process.</td>
        <td>Mandatory output pointer.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
  </tbody></table>

- **Return value**

  aclnnStatus: return status code. See [aclnn return code](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed; width: 1030px"><colgroup>
    <col style="width: 250px">
    <col style="width: 130px">
    <col style="width: 650px">
    </colgroup>
    <thead>
      <tr>
        <th>Return Value</th>
        <th>Error Code</th>
        <th>Description</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td>The passed-in hidden, weight, out, workspaceSize, or executor is a null pointer.</td>
      </tr>
      <tr>
        <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="4">161002</td>
        <td>The current platform does not support this API.</td>
      </tr>
      <tr>
        <td>The data type, data format, or dimension of the input or output does not meet the parameter description.</td>
      </tr>
      <tr>
        <td>The shapes of hidden, markovEmbOptional, weight, biasOptional, or out do not match, or the dimension, flattened row count, and K1+K2 exceed the supported range.</td>
      </tr>
      <tr>
        <td>The data type of clampLowOptional or clampHighOptional cannot be converted to FLOAT32.</td>
      </tr>
      <tr>
        <td>ACLNN_ERR_INNER_NULLPTR</td>
        <td>561103</td>
        <td>For non-empty output and K1+K2 greater than 0, L1 usage reaches or exceeds the per-core L1 capacity. See Constraints for the formula and thresholds for a 512 KiB L1.</td>
      </tr>
  </tbody></table>

## aclnnConfidenceHeadFused

- **Parameters:**
  <table style="undefined;table-layout: fixed; width: 1030px"><colgroup>
    <col style="width: 250px">
    <col style="width: 130px">
    <col style="width: 650px">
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
        <td>Workspace memory address allocated on the Device side. When the workspace size returned by the first-phase API is 0, nullptr can be passed in.</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>Input</td>
        <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnConfidenceHeadFusedGetWorkspaceSize.</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>Input</td>
        <td>Op executor returned by the first-phase API, which includes the operator computation process.</td>
      </tr>
      <tr>
        <td>stream</td>
        <td>Input</td>
        <td>Stream that specifies the task to execute.</td>
      </tr>
  </tbody></table>

- **Return value**

  aclnnStatus: return status code. See [aclnn return code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Supports valid basic formats and non-contiguous tensors, and does not support FRACTAL_NZ.
- The data types of hidden, weight, and markovEmbOptional must all be FLOAT16 or all be BFLOAT16; temperatureOptional, biasOptional, and out are FLOAT32. The length of weight is K1+K2, the leading dimension of markovEmbOptional is consistent with hidden, the shape of biasOptional is [N], and the shape of out is consistent with the shape of hidden after removing the last dimension.
- Each dimension, B*N, and K1+K2 must be within [0,UINT32_MAX]. A two-dimensional input is understood as B=1.
- For non-empty output and K1+K2 greater than 0, L1 usage must satisfy `2*(align_up(K1,16)+align_up(K2,16))+262144+biasBytes<L1Bytes`. The operator obtains L1Bytes, the per-core L1 capacity in bytes, from the target chip's platform information. biasBytes is 2048 if biasOptional is provided and 0 otherwise.
  When L1Bytes is 524288 (512 KiB), the sum of K1 and K2, each rounded up to a multiple of 16, must be less than 131072 without biasOptional or 130048 with biasOptional.
- K1=0 and K2>0 is supported. In this case, hidden is still required. Only markovEmbOptional and weight of length K2 contribute to the matrix-vector product. Post-processing is unchanged.
- When K1+K2=0, biasOptional, temperatureOptional, optional truncation, and Sigmoid computation are still executed; when B=0 or N=0, the output is empty.
- When both clamp bounds are disabled, special values of temperatureOptional affect the output as follows:
  - If the value is NaN, the output is NaN.
  - If the value is positive or negative infinity, each finite projection value after adding bias produces an output of 0.5.
- The batch axes of hidden and markovEmbOptional must be aligned one by one with out. If a batch axis of hidden or markovEmbOptional is produced by expand (stride 0 and a length greater than 1), the underlying implementation does not support this broadcast, while the aclnn API converts the input into a contiguous tensor through Contiguous before computation. When the batch count or dimensions are large, this materialization takes extra memory and may cause OOM. Ensure that the data of each batch axis is stored independently.
- Deterministic computation: aclnnConfidenceHeadFused defaults to supporting deterministic computation.

## Examples

The example uses FP16 three-dimensional features, Markov features, biasOptional[N], and temperatureOptional with value 2; the expected outputs of the two batches are both approximately [0.5621765,0.6791787,0.7772999]. FP16 data is passed in as the actual 16-bit encoding. When switching to BF16, change the encoding of the feature constant 1 to 0x3F80, change the encoding of the weight constant 0.5 to 0x3F00, and change the dtype of the corresponding Tensor to ACL_BF16.

For the complete example, see [test_aclnn_confidence_head_fused.cpp](../examples/arch35/test_aclnn_confidence_head_fused.cpp). For the compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md), and select the target chip through `--soc=ascend950` or `--soc=ascend960dt`.

```cpp
#include <cstdint>
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_confidence_head_fused.h"

#define CHECK_RET(expr)                          \
    do {                                        \
        auto ret = (expr);                       \
        if (ret != ACL_SUCCESS) {               \
            std::printf("error: %d\n", ret);    \
            return 1;                           \
        }                                       \
    } while (0)

struct Runtime {
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    ~Runtime()
    {
        if (stream != nullptr) { aclrtDestroyStream(stream); }
        if (deviceSet) { aclrtResetDevice(0); }
        if (initialized) { aclFinalize(); }
    }
};

struct DeviceTensor {
    void* data = nullptr;
    aclTensor* tensor = nullptr;
    ~DeviceTensor()
    {
        if (tensor != nullptr) { aclDestroyTensor(tensor); }
        if (data != nullptr) { aclrtFree(data); }
    }

    template <typename T>
    int Create(const std::vector<T>& values, const std::vector<int64_t>& shape, aclDataType dtype)
    {
        size_t bytes = values.size() * sizeof(T);
        CHECK_RET(aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_RET(aclrtMemcpy(data, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        std::vector<int64_t> strides(shape.size(), 1);
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0,
                                 ACL_FORMAT_ND, shape.data(), shape.size(), data);
        return tensor == nullptr ? 1 : 0;
    }
};

struct Workspace {
    void* data = nullptr;
    ~Workspace() { if (data != nullptr) { aclrtFree(data); } }
};

int main()
{
    Runtime runtime;
    CHECK_RET(aclInit(nullptr));
    runtime.initialized = true;
    CHECK_RET(aclrtSetDevice(0));
    runtime.deviceSet = true;
    CHECK_RET(aclrtCreateStream(&runtime.stream));

    DeviceTensor hidden, weight, markov, temperatureOptional, biasOptional, out;
    CHECK_RET(hidden.Create(std::vector<uint16_t>(12, 0x3C00), {2, 3, 2}, ACL_FLOAT16));
    CHECK_RET(weight.Create(std::vector<uint16_t>(3, 0x3800), {3}, ACL_FLOAT16));
    CHECK_RET(markov.Create(std::vector<uint16_t>(6, 0x3C00), {2, 3, 1}, ACL_FLOAT16));
    CHECK_RET(temperatureOptional.Create(std::vector<float>{2.0f}, {1}, ACL_FLOAT));
    CHECK_RET(biasOptional.Create(std::vector<float>{-1.0f, 0.0f, 1.0f}, {3}, ACL_FLOAT));
    CHECK_RET(out.Create(std::vector<float>(6, 0.0f), {2, 3}, ACL_FLOAT));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CHECK_RET(aclnnConfidenceHeadFusedGetWorkspaceSize(hidden.tensor, weight.tensor, markov.tensor,
                 temperatureOptional.tensor, biasOptional.tensor, nullptr, nullptr, out.tensor, &workspaceSize, &executor));
    Workspace workspace;
    if (workspaceSize != 0) {
        CHECK_RET(aclrtMalloc(&workspace.data, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    auto status = aclnnConfidenceHeadFused(workspace.data, workspaceSize, executor, runtime.stream);
    // Synchronize before releasing device buffers, including the execution-error path.
    auto syncStatus = aclrtSynchronizeStream(runtime.stream);
    CHECK_RET(status);
    CHECK_RET(syncStatus);
    std::vector<float> result(6);
    CHECK_RET(aclrtMemcpy(result.data(), result.size() * sizeof(float), out.data,
                         result.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
    for (float value : result) { std::printf("%.7f\n", value); }
    return 0;
}
```
