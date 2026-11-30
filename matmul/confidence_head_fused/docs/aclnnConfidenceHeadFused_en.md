# aclnnConfidenceHeadFused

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

- API functions: `hidden` and the optional `markovEmbOptional` are logically concatenated along the last dimension, multiplied by `weight` as a matrix-vector product, and added with the optional `biasOptional`. After temperature scaling by `temperatureOptional`, optional truncation, and the Sigmoid computation, the confidence of each row is output. The data types of the matrix multiplication accumulation, post-processing, and output are FLOAT32.
- Computation formula:

  The following uses a 3D input as an example. For a 2D input, the batch subscript $b$ is omitted. $K_1$ is the length of the last dimension of hidden. When markovEmbOptional is nullptr, $K_2=0$. Otherwise, $K_2$ is the length of its last dimension. The length of weight is $K_1+K_2$.

  1. After the logical concatenation along the last dimension, compute the matrix-vector product and add the bias:

     $$
     z_{b,n}=\sum_{k=0}^{K_1-1}\mathrm{hidden}_{b,n,k}\,\mathrm{weight}_k
     +\sum_{k=0}^{K_2-1}\mathrm{markovEmbOptional}_{b,n,k}\,\mathrm{weight}_{K_1+k}+p_n
     $$

     When $K_2=0$, the second term is 0. When biasOptional is nullptr, $p_n=0$. Otherwise, $p_n=\mathrm{biasOptional}_n$, shared across all batches.

  2. Scale by the temperature to obtain the input of the exponential function:

     $$
     T=\begin{cases}
     1, & \mathrm{temperatureOptional}=\mathrm{nullptr}\text{ or }\mathrm{temperatureOptional}[0]=0,\\
     \mathrm{temperatureOptional}[0], & \text{other cases},
     \end{cases}
     \qquad u_{b,n}=-\frac{z_{b,n}}{T}
     $$

  3. Handle the lower limit first, then the upper limit, and finally compute the Sigmoid:

     $$
     \begin{aligned}
     v_{b,n}&=\begin{cases}u_{b,n},&L=-C,\\\max(u_{b,n},L),&L\ne-C,\end{cases}\\
     w_{b,n}&=\begin{cases}v_{b,n},&H=C,\\\min(v_{b,n},H),&H\ne C,\end{cases}\\
     \mathrm{out}_{b,n}&=\frac{1}{1+\exp(w_{b,n})}
     \end{aligned}
     $$

     Here, $C=\operatorname{FP32}(\mathrm{INT32\_MAX})=2147483648.0$. When clampLowOptional is nullptr, $L=-C$. Otherwise, $L$ is its FLOAT32 value. When clampHighOptional is nullptr, $H=C$. Otherwise, $H$ is its FLOAT32 value. Explicitly passing the convention value also skips the corresponding truncation.

## Prototype

Each operator is a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnConfidenceHeadFusedGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation process, and then call the "aclnnConfidenceHeadFused" API to execute the computation.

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

When calling the API, all parameters must be explicitly passed. If an optional input is not used, pass nullptr at the corresponding position.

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
        <th>Instructions</th>
        <th>Data Type</th>
        <th>Data Format</th>
        <th>Shape</th>
        <th>Non-contiguous</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>hidden</td>
        <td>Input</td>
        <td>Feature to be projected, corresponding to hidden in the formula.</td>
        <td><li>Required. The shape is [N,K1] or [B,N,K1].</li></td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
        <td>2, 3</td>
        <td>√</td>
      </tr>
      <tr>
        <td>weight</td>
        <td>Input</td>
        <td>Projection weight shared by all rows, corresponding to weight in the formula.</td>
        <td><li>Required. The shape is [K1+K2], and the data type is the same as that of hidden.</li></td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>markovEmbOptional</td>
        <td>Input</td>
        <td>Optional Markov feature, corresponding to markovEmbOptional in the formula.</td>
        <td><li>Optional parameter. When nullptr is passed, the Markov feature is not concatenated, and K2=0. When not empty, the shape is [N,K2] or [B,N,K2], and the rank, leading dimensions, and data type are the same as those of hidden.</li></td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
        <td>2, 3</td>
        <td>√</td>
      </tr>
      <tr>
        <td>temperatureOptional</td>
        <td>Input</td>
        <td>Temperature coefficient, used to determine the effective temperature T in the formula.</td>
        <td><li>Optional parameter. When not empty, it is a [1] tensor. When nullptr is passed or the current value is +0/-0, the temperature is computed as 1. Other values (including negative values) use the current value, and the input tensor is not modified.</li></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>biasOptional</td>
        <td>Input</td>
        <td>Bias added along the N dimension, used to determine p_n in the formula.</td>
        <td><li>Optional parameter. When nullptr is passed, no bias is added. When not empty, the shape is [N], and the same biasOptional[n] is used for the same n across all batches. When N&gt;1, [1] broadcasting is not accepted.</li></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>clampLowOptional</td>
        <td>Input</td>
        <td>Lower truncation limit of the exponential input, corresponding to L in the formula.</td>
        <td><li>Optional parameter. When a null pointer is passed, the lower-limit truncation is not performed. When a value is passed, it must be convertible to FLOAT32. If the converted value equals -2147483648.0, the lower-limit truncation is not performed either.</li></td>
        <td>aclScalar</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>clampHighOptional</td>
        <td>Input</td>
        <td>Upper truncation limit of the exponential input, corresponding to H in the formula.</td>
        <td><li>Optional parameter. When a null pointer is passed, the upper-limit truncation is not performed. When a value is passed, it must be convertible to FLOAT32. If the converted value equals 2147483648.0, the upper-limit truncation is not performed either.</li></td>
        <td>aclScalar</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>Output</td>
        <td>Confidence of each row, corresponding to out in the formula.</td>
        <td><li>Required. It is created by the caller. The shape is [N] or [B,N], which is the same as the leading dimensions of hidden.</li></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1, 2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>Output</td>
        <td>Returns the workspace size to be requested on the Device.</td>
        <td>Required output pointer.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>Output</td>
        <td>Returns the op executor, which contains the operator computation process.</td>
        <td>Required output pointer.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
  </tbody></table>

- **Return value:**

  aclnnStatus: the return status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API completes the input validation and reports an error in the following scenarios:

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
        <td>One of the passed hidden, weight, out, workspaceSize, or executor is a null pointer.</td>
      </tr>
      <tr>
        <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="4">161002</td>
        <td>The current platform does not support this API.</td>
      </tr>
      <tr>
        <td>The data type, data format, or shape of an input or output does not meet the parameter description.</td>
      </tr>
      <tr>
        <td>The shapes of hidden, markovEmbOptional, weight, biasOptional, or out do not match, or the dimensions, flattened row count, and K1+K2 exceed [0,UINT32_MAX].</td>
      </tr>
      <tr>
        <td>The data type of clampLowOptional or clampHighOptional cannot be converted to FLOAT32.</td>
      </tr>
      <tr>
        <td>ACLNN_ERR_INNER_NULLPTR</td>
        <td>561103</td>
        <td>When the output is not empty and K1+K2 is greater than 0, the L1 usage reaches or exceeds the per-core L1 capacity of the device (see Constraints).</td>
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
        <td>Memory address of the workspace requested on the Device. When the workspace size returned by the first-phase API is 0, nullptr can be passed.</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>Input</td>
        <td>Workspace size requested on the Device, obtained from the first-phase API aclnnConfidenceHeadFusedGetWorkspaceSize.</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>Input</td>
        <td>Op executor returned by the first-phase API, which contains the operator computation process.</td>
      </tr>
      <tr>
        <td>stream</td>
        <td>Input</td>
        <td>Stream that specifies the execution task.</td>
      </tr>
  </tbody></table>

- **Return value:**

  aclnnStatus: the return status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Valid basic formats and non-contiguous tensors are supported. FRACTAL_NZ is not supported.
- hidden, weight, and markovEmbOptional must have the same data type, either all FLOAT16 or all BFLOAT16. temperatureOptional, biasOptional, and out are FLOAT32. The length of weight is K1+K2, the leading dimensions of markovEmbOptional are the same as those of hidden, biasOptional has shape [N], and out has the same shape as hidden without the last dimension.
- Each dimension, B*N, and K1+K2 must be within [0,UINT32_MAX]. A 2D input is interpreted as B=1.
- When B*N and K1+K2 are both greater than 0, the L1 usage must satisfy `2*(align_up(K1,16)+align_up(K2,16))+262144+biasBytes<L1Bytes`. align_up(value,16) indicates that value is aligned up to a multiple of 16. L1Bytes is the per-core L1 capacity of the device (in bytes). When biasOptional is passed, biasBytes is 2048. Otherwise, it is 0.
- When K1+K2=0, the biasOptional, temperatureOptional, optional truncation, and Sigmoid computations are still performed. When B=0 or N=0, the output is empty.
- Deterministic computation: aclnnConfidenceHeadFused supports deterministic computation by default.

## Examples

The example uses FP16 3D features, a Markov feature, biasOptional[N], and a temperatureOptional value of 2. The expected outputs of both batches are approximately [0.5621765, 0.6791787, 0.7772999]. The FP16 data is passed with the real 16-bit encoding. When switching to BF16, change the encoding of the feature constant 1 to 0x3F80, the encoding of the weight constant 0.5 to 0x3F00, and change the dtype of the corresponding tensors to ACL_BF16.

For the complete example, see [test_aclnn_confidence_head_fused.cpp](../examples/arch35/test_aclnn_confidence_head_fused.cpp). For the compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md). Select the target chip with `--soc=ascend950`.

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
