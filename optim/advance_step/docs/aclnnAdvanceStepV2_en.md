# aclnnAdvanceStepV2

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:35:47.577Z pushedAt=2026-11-25T07:56:35.633Z nl=2 -->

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

- Description:

  vLLM is a high-performance LLM inference and serving framework focused on optimizing the inference efficiency of large-scale language models. Its core features include PageAttention and efficient memory management. The primary function of the advance_step operator is to advance the inference step, i.e., updating the model state at each generation step and generating new inputTokens, inputPositions, seqLens, and slotMapping, thereby improving efficiency for vLLM inference.

- Formula:

  V2 speculation path (specToken and acceptedNum are passed in simultaneously, numSeqs == numQueries, specNum is the length of the second dimension of specToken, tokenEachReqs = specNum + 1).

  $$
  blockTablesStride = blockTables.stride(0)
  $$

  Let the sequence index be i ∈ [0, numSeqs) and the token index within a sequence be j ∈ [0, tokenEachReqs). The updated position is nextPos_{i,j} = inputPositions[i * tokenEachReqs + j] + acceptedNum[i] + 1:

  $$
  inputTokens[i * tokenEachReqs] = lastToken_i
  $$

  where lastToken_i is the element before the first -1 after padding -1 to the end of row i of sampledTokenIds. If the row starts with -1, lastToken_i = -1.

  $$
  inputTokens[i * tokenEachReqs + 1 : (i+1) * tokenEachReqs] = specToken[i, :]
  $$

  $$
  inputPositions[i * tokenEachReqs + j] = nextPos_{i,j}
  $$

  $$
  seqLens[i * tokenEachReqs + j] = nextPos_{i,j} + 1
  $$

  $$
slotMapping[i * tokenEachReqs + j] = blockTablesFlat[⌊nextPos_{i,j} / blockSize⌋ + blockTablesStride * i] * blockSize + nextPos_{i,j} \% blockSize
  $$

## Prototype

Each operator is a [two-phase API](../../../docs/en/context/two_phase_api.md). First call "aclnnAdvanceStepV2GetWorkspaceSize" to obtain the input parameters and compute the required workspace size according to the computation flow. Then call "aclnnAdvanceStepV2" to execute the computation.

```Cpp
aclnnStatus aclnnAdvanceStepV2GetWorkspaceSize(
  aclTensor *inputTokensRef,
  const aclTensor *sampledTokenIds,
  aclTensor *inputPositionsRef,
  aclTensor *seqLensRef,
  aclTensor *slotMappingRef,
  const aclTensor *blockTables,
  const aclTensor *specTokenOptional,
  const aclTensor *acceptedNumOptional,
  int64_t          numSeqs,
  int64_t          numQueries,
  int64_t          blockSize,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnAdvanceStepV2(
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

## aclnnAdvanceStepV2GetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 271px">
  <col style="width: 115px">
  <col style="width: 250px">
  <col style="width: 300px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 138px">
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
      <th>Shape</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>inputTokens (aclTensor*)</td>
      <td>Input/Output</td>
      <td>Input/output parameter for the AdvanceStepV2 computation to be performed. It is the output inputTokens in the formula, used to update the token values in the vLLM model.</td>
      <td><ul><li>Empty tensor is not supported.</li><li>Shape is [numSeqs * (1+specNum)], where specNum is the length of the second dimension of specToken.</li><li>Value range is a non-negative integer (0 is a valid value).</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sampledTokenIds (aclTensor*)</td>
      <td>Input</td>
      <td>Input parameter for the AdvanceStepV2 computation to be performed, used to store token IDs. It is the input sampledTokenIds in the formula.</td>
      <td><ul><li>Empty tensor is not supported.</li><li>The length of the first dimension is consistent with numSeqs, and the length of the second dimension is 1+specNum.</li><li>Value range is a non-negative integer (0 is a valid value), and -1 is the sentinel value for no accepted token.</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
     <tr>
      <td>inputPositions (aclTensor*)</td>
      <td>Input/Output</td>
      <td>Input/output parameter for the AdvanceStepV2 computation to be performed. It is the output inputPositions in the formula, used to record the token index.</td>
      <td><ul><li>Empty tensor is not supported.</li><li>Shape is [numSeqs * (1+specNum)].</li><li>Value range is a non-negative integer (0 is a valid value).</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>seqLens (aclTensor*)</td>
      <td>Input/Output</td>
      <td>Input/output parameter for the AdvanceStepV2 computation to be performed, used to record the sequence length under different blockIdx. It is the input/output seqLens in the formula.</td>
      <td><ul><li>Empty tensor is not supported.</li><li>Shape is [numSeqs * (1+specNum)].</li><li>Value range is a non-negative integer (0 is a valid value).</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
      <tr>
      <td>slotMapping (aclTensor*)</td>
      <td>Input/Output</td>
      <td>Input/output parameter for the AdvanceStepV2 computation to be performed. It is the output slotMapping in the formula, used to map the position of a token value in a sequence to a physical position.</td>
      <td><ul><li>Empty tensor is not supported.</li><li>Shape is [numSeqs * (1+specNum)].</li><li>Value range is a non-negative integer (0 is a valid value).</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>blockTables (aclTensor*)</td>
      <td>Input</td>
      <td>Input parameter for the AdvanceStepV2 computation to be performed, used to record the physical block number of a block under different blockIdx. It is the input blockTables in the formula.</td>
      <td><ul><li>Empty tensor is not supported.</li><li>The length of the first dimension is consistent with numSeqs, and the length of the second dimension blockTablesStride is greater than 0 and must cover the block index of the updated position: on the V2 path, it is computed by the updated position per sequence (inputPositions value + acceptedNum[i] + 1), which must be less than blockTablesStride*blockSize; on the fallback V1 path, it is computed by the maximum seqLens before update divided by blockSize.</li><li>Value range is a non-negative integer (0 is a valid value).</li><li>An updated position out of the blockTables coverage range is an undefined input domain. The kernel performs a defensive check on the lookup table subscript out-of-bounds and writes 0.</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
      <tr>
      <td>specTokenOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Input parameter for the AdvanceStepV2 computation to be performed, used to record the token index of the current speculation model.</td>
      <td><ul><li>Optional input: passing in an empty tensor (numel==0) is treated as not passed in, and the V1 path is used.</li><li>The length of the first dimension is consistent with numSeqs, and the length of the second dimension is specNum.</li><li>Value range is a non-negative integer (0 is a valid value).</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
      <tr>
      <td>acceptedNumOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Input parameter for the AdvanceStepV2 computation to be performed, used to record the number of accepted speculation tokens per request.</td>
      <td><ul><li>Optional input: passing in an empty tensor (numel==0) is treated as not passed in, and the V1 path is used.</li><li>The length of the shape is consistent with numSeqs.</li><li>Value range is a non-negative integer (0 is a valid value).</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
      <tr>
      <td>numSeqs (int64_t)</td>
      <td>Input</td>
      <td>Records the number of input sequences. Its size is consistent with the length of seqLens.</td>
      <td><ul><li>Value range is a positive integer greater than 0 and less than 200000000.</li><li>V2 path (specToken and acceptedNum are passed in simultaneously): the value of numSeqs is consistent with the value of the input numQueries.</li><li>When the optional inputs are not passed in or only one is passed in, the V1 path is used: numSeqs must be greater than numQueries, the length of 1-D inputs such as inputTokens is numSeqs, sampledTokenIds is [numQueries, 1], and the applicable constraints are described in aclnnAdvanceStep.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>numQueries (int64_t)</td>
      <td>Input</td>
      <td>Records the number of input queries. Its size is consistent with the length of the first dimension of sampledTokenIds.</td>
      <td>Value range is a positive integer greater than 0.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
     <tr>
      <td>blockSize (int64_t)</td>
      <td>Input</td>
      <td>Size of each block, corresponding to blockSize in the formula.</td>
      <td>Value range is a positive integer greater than 0.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the Device side.</td>
      <td>-</td>
      <td>-</td>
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
  </tbody>
  </table>

- **Return value**

aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

The first-phase API performs input parameter validation and returns an error in the following scenarios:

<table style="undefined;table-layout: fixed; width: 1048px"><colgroup>
<col style="width: 319px">
<col style="width: 108px">
<col style="width: 621px">
</colgroup>
<thead>
  <tr>
    <th>Error Code</th>
    <th>Error Code</th>
    <th>Description</th>
  </tr></thead>
<tbody>
  <tr>
    <td>ACLNN_ERR_PARAM_NULLPTR</td>
    <td>161001</td>
    <td>The passed-in inputTokens, sampledTokenIds, inputPositions, seqLens, slotMapping, and blockTables are null pointers. The optional inputs specTokenOptional and acceptedNumOptional may be null pointers (equivalent to not passed in, using the V1 path).</td>
  </tr>
  <tr>
    <td>ACLNN_ERR_PARAM_INVALID</td>
    <td>161002</td>
    <td>The data types of inputTokens, sampledTokenIds, inputPositions, seqLens, slotMapping, blockTables, specToken, and acceptedNum are not in the supported range.</td>
  </tr>
  <tr>
    <td rowspan="8">aclnnAdvanceStepV2GetWorkspaceSize failed</td>
    <td rowspan="8">561002</td>
    <td>(V2 path) The shape length of the inputs inputTokens, inputPositions, seqLens, and slotMapping is not numSeqs * (1 + specNum).</td>
  </tr>
  <tr>
    <td>(V2 path) The length of the first dimension of the input sampledTokenIds is inconsistent with numSeqs, or the length of the second dimension is not 1 + specNum.</td>
  </tr>
  <tr>
    <td>(V2 path) When the input specToken is non-null, the length of its first dimension is inconsistent with numSeqs, or its dimension is not 2.</td>
  </tr>
  <tr>
    <td>(V2 path) The shape length of the input acceptedNum is inconsistent with numSeqs.</td>
  </tr>
  <tr>
    <td>The length of the first dimension of the input blockTables is inconsistent with numSeqs, or the length of the second dimension is not a positive number.</td>
  </tr>
  <tr>
    <td>(V2 path) The value of the input numSeqs is not equal to the value of the input numQueries.</td>
  </tr>
  <tr>
    <td>numSeqs, numQueries, and blockSize are not positive integers greater than 0, or numSeqs is not less than 200000000.</td>
  </tr>
  <tr>
    <td>(V2 path) specNum is too large, causing the input buffer per sequence to exceed the available UB budget (Invalid ubRequired). The upper limit of the specNum scale depends on the available chip UB. The per-sequence buffer corresponding to tokenEachReqs must be within the UB budget.</td>
  </tr>
 </tbody>
</table>

## aclnnAdvanceStepV2

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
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
      <td>Workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnAdvanceStepV2GetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which includes the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the task to be executed.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- API path constraints:
  - The V2 path requires specToken and acceptedNum to be passed in simultaneously and both non-null, specNum (the length of the second dimension of specToken) to be greater than 0, and numSeqs to be equal to numQueries.
  - When only one of specToken or acceptedNum is passed in, or neither is passed in (including passing in an empty tensor; specToken is an empty tensor when specNum is 0), the V1 path is used. The V1 path requires numSeqs to be greater than numQueries. If not satisfied, 561002 is returned.
  - For scenarios without speculative decoding, aclnnAdvanceStep can be evaluated. However, the numSeqs and numQueries constraints of the V1 path differ from those of the V2 path and cannot be directly replaced equivalently.
- Host-side validation constraints (validated in the tiling phase; an error is reported and execution terminates when not satisfied):
  - Data type: all inputs and outputs support only INT64.
  - Data format: all inputs support only ND.
  - Attribute constraints: numSeqs, numQueries, and blockSize must be integers greater than 0, and numSeqs must be less than 200000000. The V2 path requires numSeqs to be equal to numQueries.
  - Shape constraints: the shape of inputTokens, inputPositions, seqLens, and slotMapping must be [numSeqs * (1 + specNum)] (specNum is the length of the second dimension of specToken). The shape of sampledTokenIds must be [numSeqs, (1 + specNum)]. The shape of specToken must be [numSeqs, specNum]. The shape of acceptedNum must be [numSeqs]. blockTables is 2-D [numSeqs, blockTablesStride], and the length of the second dimension must be greater than 0.
  - Optional input constraints: specToken and acceptedNum must be passed in simultaneously or not passed in simultaneously. Passing in an empty tensor is treated as not passed in (fallback to the V1 path). When only one is passed in, the V1 path is used and that input is not involved in computation.
  - All required inputs do not support empty tensors.
- User-guaranteed constraints (involving data content or memory layout; neither the Host side nor the kernel side validates data values, and the caller guarantees them; violation may cause computation errors or undefined behavior):
  - All input tensors must be contiguous. Non-contiguous tensors are not supported.
  - Default value range of input parameters: input data values must be non-negative integers that satisfy the business semantics (token ID, sequence length, block number, physical slot, etc., with 0 being a valid value). Token IDs use the non-negative global value range of INT64. sampledTokenIds additionally supports the -1 sentinel value (indicating no accepted token; when the row starts with -1, lastToken is -1). inputTokens and slotMapping are in-place output tensors (input values are not involved in computation; the V2 path fully overrides and writes back).
  - blockTables lookup coverage constraint: the second dimension of blockTables must cover the block index of the updated position, that is, pos + acceptedNum + 1 < blockTablesStride * blockSize (pos is the inputPositions value before update).
  - Out-of-bounds protection behavior: on the V2 path, for lookup table column numbers outside the contract (q ∉ [0, blockTablesStride), including cross-row flat subscripts and negative values), the kernel defensively writes 0, masking both the block number and the remainder, so no out-of-bounds GM read occurs. The computation semantics of this input domain are undefined.
- V2 path scale constraints:
  - specNum is limited by the UB budget of the input buffer per sequence. When tokenEachReqs=specNum+1 is too large, tiling fails with Invalid ubRequired (rejected with 561002). The upper limit of the specNum scale depends on the available chip UB.
- V2 path value range constraints:
  - blockSize and blockTablesStride must be less than 2^31 (validated in tiling; 561002 is reported when violated).
  - Intermediate computation uses int32: the values of inputPositions and acceptedNum and the slotMapping computation result must be within the int32 representation domain. Token IDs (sampledTokenIds, specToken) use the non-negative global value range of INT64. Only the -1 sentinel retrieval goes through fp32 (non-1 values that fp32 cannot represent exactly are not misjudged as sentinels; out-of-boundary values have been verified by use cases).
- Memory constraint: this operator does not use workspace (the workspaceSize returned by GetWorkspaceSize is 0).
- Deterministic computation:
  - aclnnAdvanceStepV2 defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_advance_step_v2.h"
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
    std::vector<int64_t> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("advanceStepV2 result[%ld] is: %ld\n", i, resultData[i]);
    }
}

int Init(int64_t deviceId, aclrtStream* stream)
{
    // Boilerplate, resource initialization.
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
        (void)aclFinalize();
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
        return ret;
    }
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate device-side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host-side data to device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create an aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
    // Fill in deviceId according to the actual device.
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    void* input1DeviceAddr = nullptr;
    aclTensor* input1 = nullptr;
    void* input2DeviceAddr = nullptr;
    aclTensor* input2 = nullptr;
    void* input3DeviceAddr = nullptr;
    aclTensor* input3 = nullptr;
    void* input4DeviceAddr = nullptr;
    aclTensor* input4 = nullptr;
    void* input5DeviceAddr = nullptr;
    aclTensor* input5 = nullptr;
    void* input6DeviceAddr = nullptr;
    aclTensor* input6 = nullptr;
    void* input7DeviceAddr = nullptr;
    aclTensor* input7 = nullptr;
    void* input8DeviceAddr = nullptr;
    aclTensor* input8 = nullptr;
    void* workspaceAddr = nullptr;

    auto cleanup = [&]() {
        if (input1 != nullptr) {
            aclDestroyTensor(input1);
        }
        if (input2 != nullptr) {
            aclDestroyTensor(input2);
        }
        if (input3 != nullptr) {
            aclDestroyTensor(input3);
        }
        if (input4 != nullptr) {
            aclDestroyTensor(input4);
        }
        if (input5 != nullptr) {
            aclDestroyTensor(input5);
        }
        if (input6 != nullptr) {
            aclDestroyTensor(input6);
        }
        if (input7 != nullptr) {
            aclDestroyTensor(input7);
        }
        if (input8 != nullptr) {
            aclDestroyTensor(input8);
        }
        if (input1DeviceAddr != nullptr) {
            aclrtFree(input1DeviceAddr);
        }
        if (input2DeviceAddr != nullptr) {
            aclrtFree(input2DeviceAddr);
        }
        if (input3DeviceAddr != nullptr) {
            aclrtFree(input3DeviceAddr);
        }
        if (input4DeviceAddr != nullptr) {
            aclrtFree(input4DeviceAddr);
        }
        if (input5DeviceAddr != nullptr) {
            aclrtFree(input5DeviceAddr);
        }
        if (input6DeviceAddr != nullptr) {
            aclrtFree(input6DeviceAddr);
        }
        if (input7DeviceAddr != nullptr) {
            aclrtFree(input7DeviceAddr);
        }
        if (input8DeviceAddr != nullptr) {
            aclrtFree(input8DeviceAddr);
        }
        if (workspaceAddr != nullptr) {
            aclrtFree(workspaceAddr);
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
    };

    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); cleanup(); return ret);

    // 2. Construct inputs and outputs. Customize the construction according to the API.
    std::vector<int64_t> input1Shape = {72};
    std::vector<int64_t> input2Shape = {8, 9};
    std::vector<int64_t> input3Shape = {72};
    std::vector<int64_t> input4Shape = {72};
    std::vector<int64_t> input5Shape = {72};
    std::vector<int64_t> input6Shape = {8, 1000};
    std::vector<int64_t> input7Shape = {8, 8};
    std::vector<int64_t> input8Shape = {8};
    std::vector<int64_t> input1HostData(8 * 9, 1);
    std::vector<int64_t> input2HostData(8 * 9, 1);
    std::vector<int64_t> input3HostData(8 * 9, 1);
    std::vector<int64_t> input4HostData(8 * 9, 8);
    std::vector<int64_t> input5HostData(8 * 9, 1);
    std::vector<int64_t> input6HostData(8 * 1000, 1);
    std::vector<int64_t> input7HostData(8 * 8, 1);
    std::vector<int64_t> input8HostData(8, 1);

    // Create the input aclTensor.
    ret = CreateAclTensor(input1HostData, input1Shape, &input1DeviceAddr, aclDataType::ACL_INT64, &input1);
    CHECK_RET(ret == ACL_SUCCESS, cleanup(); return ret);
    ret = CreateAclTensor(input2HostData, input2Shape, &input2DeviceAddr, aclDataType::ACL_INT64, &input2);
    CHECK_RET(ret == ACL_SUCCESS, cleanup(); return ret);
    ret = CreateAclTensor(input3HostData, input3Shape, &input3DeviceAddr, aclDataType::ACL_INT64, &input3);
    CHECK_RET(ret == ACL_SUCCESS, cleanup(); return ret);
    ret = CreateAclTensor(input4HostData, input4Shape, &input4DeviceAddr, aclDataType::ACL_INT64, &input4);
    CHECK_RET(ret == ACL_SUCCESS, cleanup(); return ret);
    ret = CreateAclTensor(input5HostData, input5Shape, &input5DeviceAddr, aclDataType::ACL_INT64, &input5);
    CHECK_RET(ret == ACL_SUCCESS, cleanup(); return ret);
    ret = CreateAclTensor(input6HostData, input6Shape, &input6DeviceAddr, aclDataType::ACL_INT64, &input6);
    CHECK_RET(ret == ACL_SUCCESS, cleanup(); return ret);
    ret = CreateAclTensor(input7HostData, input7Shape, &input7DeviceAddr, aclDataType::ACL_INT64, &input7);
    CHECK_RET(ret == ACL_SUCCESS, cleanup(); return ret);
    ret = CreateAclTensor(input8HostData, input8Shape, &input8DeviceAddr, aclDataType::ACL_INT64, &input8);
    CHECK_RET(ret == ACL_SUCCESS, cleanup(); return ret);

    int64_t numseq = 8;
    int64_t specnum = 8;
    int64_t blocksize = 8;

    // 3. Call the CANN operator library API. Change it to the specific API name.
    uint64_t workspaceSize = 16 * 1024 * 1024;
    aclOpExecutor* executor = nullptr;

    // Call the first-phase API of aclnnAdvanceStepV2.
    ret = aclnnAdvanceStepV2GetWorkspaceSize(input1, input2, input3, input4, input5, input6, input7, input8, numseq,
                                             numseq, blocksize, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAdvanceStepV2GetWorkspaceSize failed. ERROR: %d\n", ret); cleanup();
              return ret);

    // Allocate device memory according to the workspaceSize computed by the first-phase API.
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); cleanup(); return ret);
    }

    // Call the second-phase API of aclnnAdvanceStepV2.
    ret = aclnnAdvanceStepV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAdvanceStepV2 failed. ERROR: %d\n", ret); cleanup(); return ret);

    // 4. (Boilerplate) Synchronize and wait for the task to finish.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); cleanup(); return ret);

    // 5. Obtain the output values and copy the results from device-side memory to the host side. Modify according to the specific API definition.
    PrintOutResult(input1Shape, &input1DeviceAddr);
    PrintOutResult(input2Shape, &input2DeviceAddr);
    PrintOutResult(input3Shape, &input3DeviceAddr);
    PrintOutResult(input4Shape, &input4DeviceAddr);
    PrintOutResult(input5Shape, &input5DeviceAddr);
    cleanup();
    return 0;
}
```
