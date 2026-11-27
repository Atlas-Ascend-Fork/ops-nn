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

- API function: Logically concatenate hidden and the optional markovEmbOptional along the last dimension, perform a matrix-vector multiplication with weight, add the optional biasOptional, scale by temperatureOptional, apply optional clamping and the Sigmoid computation, and output the confidence of each row. The data types of the matrix multiplication accumulation, post-processing, and output are FLOAT32.
- Computation formulas:

  The following uses a 3D input as an example. For a 2D input, omit the batch subscript $b$. $K_1$ is the length of the last dimension of hidden. When markovEmbOptional is nullptr, $K_2=0$; otherwise, $K_2$ is the length of its last dimension. The length of weight is $K_1+K_2$.

  1. After the logical concatenation along the last dimension, compute the matrix-vector multiplication and add the bias:

     $$
     z_{b,n}=\sum_{k=0}^{K_1-1}\mathrm{hidden}_{b,n,k}\,\mathrm{weight}_k
     +\sum_{k=0}^{K_2-1}\mathrm{markovEmbOptional}_{b,n,k}\,\mathrm{weight}_{K_1+k}+p_n
     $$

     When $K_2=0$, the second term is 0. When biasOptional is nullptr, $p_n=0$; otherwise, $p_n=\mathrm{biasOptional}_n$, and it is shared across batches.

  2. Apply temperature scaling to obtain the input of the exponential function:

     $$
     T=\begin{cases}
     1, & \mathrm{temperatureOptional}=\mathrm{nullptr}\text{或}\mathrm{temperatureOptional}[0]=0,\\
     \mathrm{temperatureOptional}[0], & \text{其他情况},
     \end{cases}
     \qquad u_{b,n}=-\frac{z_{b,n}}{T}
     $$

  3. Process the lower bound first, then the upper bound, and finally compute the Sigmoid:

     $$
     \begin{aligned}
     v_{b,n}&=\begin{cases}u_{b,n},&L=-C,\\\max(u_{b,n},L),&L\ne-C,\end{cases}\\
     w_{b,n}&=\begin{cases}v_{b,n},&H=C,\\\min(v_{b,n},H),&H\ne C,\end{cases}\\
     \mathrm{out}_{b,n}&=\frac{1}{1+\exp(w_{b,n})}
     \end{aligned}
     $$

     $C=\operatorname{FP32}(\mathrm{INT32\_MAX})=2147483648.0$. When clampLowOptional is nullptr, $L=-C$; otherwise, $L$ is its FLOAT32 value. When clampHighOptional is nullptr, $H=C$; otherwise, $H$ is its FLOAT32 value. Explicitly passing the agreed values also skips the corresponding clamping.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnConfidenceHeadFusedGetWorkspaceSize" API to obtain the workspace size required for the computation and the executor that contains the operator computation flow. Then call the "aclnnConfidenceHeadFused" API to execute the computation.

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

When calling the API, you must explicitly pass all parameters. When you do not use an optional input, pass nullptr at the corresponding position.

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
        <td>The features to be projected, corresponding to hidden in the formula.</td>
        <td><li>Required. The shape is [N,K1] or [B,N,K1].</li></td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
        <td>2, 3</td>
        <td>√</td>
      </tr>
      <tr>
        <td>weight</td>
        <td>Input</td>
        <td>The projection weight shared by all rows, corresponding to weight in the formula.</td>
        <td><li>Required. The shape is [K1+K2], and the data type is the same as hidden.</li></td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>markovEmbOptional</td>
        <td>Input</td>
        <td>The optional Markov features, corresponding to markovEmbOptional in the formula.</td>
        <td><li>Optional. When you pass nullptr, the Markov features are not concatenated, and K2=0. When the value is not null, the shape is [N,K2] or [B,N,K2], and the rank, leading dimensions, and data type are the same as hidden.</li></td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
        <td>2, 3</td>
        <td>√</td>
      </tr>
      <tr>
        <td>temperatureOptional</td>
        <td>Input</td>
        <td>The temperature coefficient, used to determine the effective temperature T in the formula.</td>
        <td><li>Optional. When the value is not null, it is a [1] Tensor. When you pass nullptr or the current value is +0/-0, the computation uses a temperature of 1. Other values (including negative values) use the current value, and the input Tensor is not modified.</li></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>biasOptional</td>
        <td>Input</td>
        <td>The bias added along the N dimension, used to determine p_n in the formula.</td>
        <td><li>Optional. When you pass nullptr, no bias is added. When the value is not null, the shape is [N], and the same biasOptional[n] is used for the same n across all batches. When N&gt;1, [1] broadcasting is not accepted.</li></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>clampLowOptional</td>
        <td>Input</td>
        <td>The lower clamp bound of the exponential input, corresponding to L in the formula.</td>
        <td><li>Optional. When you pass a null pointer, no lower clamp is applied. The passed value must be convertible to FLOAT32. When it equals -2147483648.0 after conversion, no lower clamp is applied either.</li></td>
        <td>aclScalar</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>clampHighOptional</td>
        <td>Input</td>
        <td>The upper clamp bound of the exponential input, corresponding to H in the formula.</td>
        <td><li>Optional. When you pass a null pointer, no upper clamp is applied. The passed value must be convertible to FLOAT32. When it equals 2147483648.0 after conversion, no upper clamp is applied either.</li></td>
        <td>aclScalar</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>Output</td>
        <td>The confidence of each row, corresponding to out in the formula.</td>
        <td><li>Required. It is created by the caller. The shape is [N] or [B,N], consistent with the leading dimensions of hidden.</li></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1, 2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>Output</td>
        <td>Returns the workspace size that you need to apply on the Device side.</td>
        <td>Required output pointer.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>Output</td>
        <td>Returns the op executor, which contains the operator computation flow.</td>
        <td>Required output pointer.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
  </tbody></table>

- **Return Value:**

  aclnnStatus: Returns a status code. See [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed; width: 1030px"><colgroup>
    <col style="width: 250px">
    <col style="width: 130px">
    <col style="width: 650px">
    </colgroup>
    <thead>
      <tr>
        <th>Return Code</th>
        <th>Error Code</th>
        <th>Description</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td>The passed hidden, weight, out, workspaceSize, or executor is a null pointer.</td>
      </tr>
      <tr>
        <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="4">161002</td>
        <td>The current platform does not support this API.</td>
      </tr>
      <tr>
        <td>The data types, data formats, or dimensions of the inputs or outputs do not meet the parameter description.</td>
      </tr>
      <tr>
        <td>The shapes of hidden, markovEmbOptional, weight, biasOptional, or out do not match, or the dimensions, the flattened row count, and K1+K2 exceed [0,UINT32_MAX].</td>
      </tr>
      <tr>
        <td>The data types of clampLowOptional or clampHighOptional cannot be converted to FLOAT32.</td>
      </tr>
      <tr>
        <td>ACLNN_ERR_INNER_NULLPTR</td>
        <td>561103</td>
        <td>When the output is not empty and K1+K2 is greater than 0, the L1 usage reaches or exceeds the device's per-core L1 capacity (see Constraints).</td>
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
        <td>The workspace memory address applied on the Device side. When the workspace size returned by the first-phase API is 0, you can pass nullptr.</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>Input</td>
        <td>The workspace size applied on the Device side, obtained by the first-phase API aclnnConfidenceHeadFusedGetWorkspaceSize.</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>Input</td>
        <td>The op executor returned by the first-phase API, which contains the operator computation flow.</td>
      </tr>
      <tr>
        <td>stream</td>
        <td>Input</td>
        <td>Specifies the Stream for task execution.</td>
      </tr>
  </tbody></table>

- **Return Value:**

  aclnnStatus: Returns a status code. See [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Valid base formats and non-contiguous tensors are supported. FRACTAL_NZ is not supported.
- The data types of hidden, weight, and markovEmbOptional must all be FLOAT16 or all be BFLOAT16. temperatureOptional, biasOptional, and out are FLOAT32. The length of weight is K1+K2, the leading dimensions of markovEmbOptional are the same as hidden, the shape of biasOptional is [N], and the shape of out is the same as the shape of hidden without its last dimension.
- Each dimension, B*N, and K1+K2 must be in [0,UINT32_MAX]. A 2D input is interpreted as B=1.
- When B*N and K1+K2 are both greater than 0, the L1 usage must satisfy `2*(align_up(K1,16)+align_up(K2,16))+262144+biasBytes<L1Bytes`. align_up(value,16) rounds value up to a multiple of 16. L1Bytes is the device's per-core L1 capacity (in bytes). When you pass biasOptional, biasBytes is 2048; otherwise, it is 0.
- When K1+K2=0, the biasOptional, temperatureOptional, optional clamping, and Sigmoid computations are still performed. When B=0 or N=0, the output is empty.
- Deterministic computation: aclnnConfidenceHeadFused supports deterministic computation by default.

## Examples

The example uses FP16 3D features, Markov features, biasOptional[N], and a temperatureOptional value of 2. The expected outputs of both batches are approximately [0.5621765,0.6791787,0.7772999]. FP16 data is passed in its true 16-bit encoding. To switch to BF16, change the encoding of feature constant 1 to 0x3F80, the encoding of weight constant 0.5 to 0x3F00, and change the dtype of the corresponding Tensor to ACL_BF16.

For the complete example, see [test_aclnn_confidence_head_fused.cpp](../examples/arch35/test_aclnn_confidence_head_fused.cpp). For the compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md), and select the target chip by using `--soc=ascend950`.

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
