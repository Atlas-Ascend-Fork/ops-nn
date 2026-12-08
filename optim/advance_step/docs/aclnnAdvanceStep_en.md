# aclnnAdvanceStep

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:35:37.443Z pushedAt=2026-11-25T07:56:35.630Z nl=2 -->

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

  Let the query row index be i ∈ [0, numQueries) (independent of the number of AIV cores), pos_i be seqLens[i] before update, and blockTablesFlat be the one-dimensional view of blockTables expanded by row:

  $$
  blockTablesStride = blockTables.stride(0)
  $$

  $$
  inputTokens[i] = sampledTokenIds[i, 0]
  $$

  $$
  inputPositions[i] = pos_i
  $$

  $$
  seqLens[i] = pos_i + 1
  $$

  $$
  slotMapping[i] = blockTablesFlat[blockTablesStride * i + ⌊pos_i / blockSize⌋] * blockSize + (pos_i \% blockSize)
  $$

  Padding behavior: when numSeqs is greater than numQueries, the kernel writes inputTokens[j]=0, inputPositions[j]=0, and slotMapping[j]=-1 for all padding rows j ∈ [numQueries, numSeqs). The padding rows of seqLens retain the original input value. This writeback applies to the corresponding region of the caller's input tensor, and the caller must ensure that it is writable.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnAdvanceStepGetWorkspaceSize" API to obtain the input parameters and calculate the required workspace size according to the computation process, and then call the "aclnnAdvanceStep" API to perform the computation.

```Cpp
aclnnStatus aclnnAdvanceStepGetWorkspaceSize(
  aclTensor *inputTokensRef,
  const aclTensor *sampledTokenIds,
  aclTensor *inputPositionsRef,
  aclTensor *seqLensRef,
  aclTensor *slotMappingRef,
  const aclTensor *blockTables,
  int64_t          numSeqs,
  int64_t          numQueries,
  int64_t          blockSize,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnAdvanceStep(
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

## aclnnAdvanceStepGetWorkspaceSize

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
      <td>Input/output parameter of the AdvanceStep computation to be performed. It is the output inputTokens in the formula, used to update the token value in the vLLM model.</td>
      <td><ul><li>Does not support empty tensor.</li><li>The shape length is consistent with numSeqs.</li><li>The value range is a non-negative integer (0 is a valid value).</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sampledTokenIds (aclTensor*)</td>
      <td>Input</td>
      <td>Input parameter of the AdvanceStep computation to be performed, used to store token IDs. It is the input sampledTokenIds in the formula.</td>
      <td><ul><li>Does not support empty tensor.</li><li>The length of the first dimension of the shape is consistent with numQueries, and the length of the second dimension is 1.</li><li>The value range is a non-negative integer (0 is a valid value).</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
      <tr>
      <td>inputPositions (aclTensor*)</td>
      <td>Input/Output</td>
      <td>Input/output parameter of the AdvanceStep computation to be performed. It is the output inputPositions in the formula, used to record the index of the token.</td>
      <td><ul><li>Does not support empty tensor.</li><li>The shape length is consistent with numSeqs.</li><li>The value range is a non-negative integer (0 is a valid value).</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
      <tr>
      <td>seqLens (aclTensor*)</td>
      <td>Input/Output</td>
      <td>Input/output parameter of the AdvanceStep computation to be performed, used to record the length of the seq under different blockIdx. It is the input/output seqLens in the formula.</td>
      <td><ul><li>Does not support empty tensor.</li><li>The shape length is consistent with numSeqs.</li><li>The value range is a non-negative integer (0 is a valid value).</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
      <tr>
      <td>slotMapping (aclTensor*)</td>
      <td>Input/Output</td>
      <td>Input/output parameter of the AdvanceStep computation to be performed. It is the output slotMapping in the formula, used to map the position of the token value in the sequence to the physical position.</td>
      <td><ul><li>Does not support empty tensor.</li><li>The shape length is consistent with numSeqs.</li><li>The value range is a non-negative integer (0 is a valid value).</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
      <tr>
      <td>blockTables (aclTensor*)</td>
      <td>Input</td>
      <td>Input parameter of the AdvanceStep computation to be performed, used to record the physical block ID of the block under different blockIdx. It is the input blockTables in the formula.</td>
      <td><ul><li>Does not support empty tensor.</li><li>The length of the first dimension of the shape is consistent with numSeqs. The length of the second dimension must cover the block index of the updated position (in the V1 path, the updated position is equal to the seqLens value before update), that is, greater than (the maximum value in seqLens)/blockSize.</li><li>The value range is a non-negative integer (0 is a valid value).</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
      <tr>
      <td>numSeqs (int64_t)</td>
      <td>Input</td>
      <td>Records the number of input seqs. Its size is consistent with the length of seqLens.</td>
      <td><ul><li>The value range is a positive integer less than 200000000.</li><li>The value of numSeqs is greater than the value of the input numQueries.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>numQueries (int64_t)</td>
      <td>Input</td>
      <td>Records the number of input queries. Its size is consistent with the length of the first dimension of sampledTokenIds.</td>
      <td>The value range is a positive integer greater than 0.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
     <tr>
      <td>blockSize (int64_t)</td>
      <td>Input</td>
      <td>The size of each block, corresponding to blockSize in the formula.</td>
      <td>The value range is a positive integer greater than 0.</td>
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
      <td>Returns the op executor, which includes the operator computation process.</td>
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
    <td>The passed inputTokens, sampledTokenIds, inputPositions, seqLens, slotMapping, and blockTables are null pointers.</td>
  </tr>
  <tr>
    <td>ACLNN_ERR_PARAM_INVALID</td>
    <td>161002</td>
    <td>The data type of inputTokens, sampledTokenIds, inputPositions, seqLens, slotMapping, or blockTables is not within the supported range.</td>
  </tr>
  <tr>
    <td rowspan="6">aclnnAdvanceStepGetWorkspaceSize failed</td>
    <td rowspan="6">561002</td>
    <td>The length of the first dimension of the shape of the input inputTokens, inputPositions, seqLens, slotMapping, or blockTables is inconsistent with numSeqs.</td>
  </tr>
  <tr>
    <td>The attribute numSeqs, numQueries, or blockSize is not a positive integer, or numSeqs is greater than or equal to 200000000.</td>
  </tr>
  <tr>
    <td>The storage format of the input is not ND.</td>
  </tr>
  <tr>
    <td>When entering Tiling validation, any mandatory input is an empty tensor. If all four in-place outputs (inputTokens, inputPositions, seqLens, slotMapping) are empty tensors, the runtime may skip Tiling validation and return success without performing computation.</td>
  </tr>
  <tr>
    <td>The length of the first dimension of the shape of the input sampledTokenIds is inconsistent with numQueries, or the length of the second dimension of the shape is not 1.</td>
  </tr>
  <tr>
    <td>The value of the input numSeqs is less than or equal to the value of the input numQueries.</td>
  </tr>
</tbody>
</table>

## aclnnAdvanceStep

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
      <td>The workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnAdvanceStepGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which includes the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>The stream that specifies the task to be executed.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Host-side validation constraints (validated in the tiling phase; an error is reported and execution is terminated when not satisfied):
  - Data type: all inputs and outputs only support INT64.
  - Data format: all inputs only support ND.
  - Attribute constraints: numSeqs, numQueries, and blockSize must be integers greater than 0, and numSeqs must be less than 200000000. numSeqs must be greater than numQueries.
  - Shape constraints: the length of the first dimension of inputTokens, inputPositions, seqLens, slotMapping, and blockTables must be equal to numSeqs. The shape of sampledTokenIds must be [numQueries, 1]. blockTables is 2-D [numSeqs, blockTablesStride], and the length of the second dimension must be greater than 0.
  - All mandatory inputs do not support empty tensors.
- User-guaranteed constraints (involving data content or memory layout; neither the Host side nor the kernel side validates data values, and the caller must ensure them. Violation may cause computation errors or out-of-bounds access):
  - All input tensors must be contiguous. Non-contiguous tensors are not supported.
  - Default value range of input parameters: input data values must be non-negative integers that conform to the business semantics (token ID, sequence length, block ID, physical slot, etc., with 0 being a valid value). Token IDs take the full non-negative range of INT64. Among them, inputTokens and slotMapping are in-place output tensors (input values do not participate in the computation). Rows in [numQueries, numSeqs) that are not covered by padding markers retain the original input value.
  - The length of the second dimension of blockTables must be greater than the maximum value in seqLens divided by blockSize, to ensure that the block table can cover the maximum block index of all sequences (the lookup table subscript ⌊seqLens[i]/blockSize⌋ falls within row 0 of blockTables).
  - Value range violation (such as a negative position value or a position beyond the blockTables coverage) is an out-of-contract input: when the lookup table column number goes beyond the blockTables coverage of this row (q = pos/blockSize ∉ [0, blockTablesStride)), the kernel defensively does not read GM, and slotMapping defensively writes 0 (the block number and remainder are masked simultaneously, consistent with the out-of-bounds protection semantics of the aclnnAdvanceStepV2 path). This behavior is defined as a public contract: for out-of-bounds rows, slotMapping writes 0, and other outputs are computed from the original input values according to the formula. The golden has mirrored this synchronously, so out-of-contract value range use cases can be compared with normal precision.
- Memory constraint: this operator does not use workspace (the workspaceSize returned by GetWorkspaceSize is 0).
- Deterministic computation:
  - aclnnAdvanceStep defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_advance_step.h"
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
        LOG_PRINT("advanceStep result[%ld] is: %ld\n", i, resultData[i]);
    }
}

int Init(int64_t deviceId, aclrtStream* stream)
{
    // Boilerplate: resource initialization.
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

    // Calculate the strides of the contiguous tensors.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call the aclCreateTensor API to create aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
    // Fill in deviceId according to your actual device.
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

    // 2. Construct inputs and outputs. Custom construction is required according to the API definition.
    std::vector<int64_t> inputShape = {8}; // 1-D state tensor
    // blockTables is 2-D [numSeqs, blockTablesStride]. The constraint requires the length of the second dimension to be greater than
    // the maximum value of seqLens / blockSize (in this example, 7/2=3.5, so 4 is used). Each row gives the block index by sequence.
    std::vector<int64_t> blockTablesShape = {8, 4};
    std::vector<int64_t> input2Shape = {4, 1};
    std::vector<int64_t> inputHostData = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<int64_t> input2HostData = {0, 1, 2, 3};
    std::vector<int64_t> blockTablesHostData = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                                                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};

    // Create the input aclTensor.
    ret = CreateAclTensor(inputHostData, inputShape, &input1DeviceAddr, aclDataType::ACL_INT64, &input1);
    CHECK_RET(ret == ACL_SUCCESS, cleanup(); return ret);

    ret = CreateAclTensor(input2HostData, input2Shape, &input2DeviceAddr, aclDataType::ACL_INT64, &input2);
    CHECK_RET(ret == ACL_SUCCESS, cleanup(); return ret);
    ret = CreateAclTensor(inputHostData, inputShape, &input3DeviceAddr, aclDataType::ACL_INT64, &input3);
    CHECK_RET(ret == ACL_SUCCESS, cleanup(); return ret);
    ret = CreateAclTensor(inputHostData, inputShape, &input4DeviceAddr, aclDataType::ACL_INT64, &input4);
    CHECK_RET(ret == ACL_SUCCESS, cleanup(); return ret);
    ret = CreateAclTensor(inputHostData, inputShape, &input5DeviceAddr, aclDataType::ACL_INT64, &input5);
    CHECK_RET(ret == ACL_SUCCESS, cleanup(); return ret);
    ret = CreateAclTensor(blockTablesHostData, blockTablesShape, &input6DeviceAddr, aclDataType::ACL_INT64, &input6);
    CHECK_RET(ret == ACL_SUCCESS, cleanup(); return ret);

    int64_t numseq = 8;
    int64_t numqueries = 4;
    int64_t blocksize = 2;

    // 3. Call the CANN operator library API. Change it to the specific API name.
    uint64_t workspaceSize = 16 * 1024 * 1024;
    aclOpExecutor* executor = nullptr;

    // Call the first-phase API of aclnnAdvanceStep.
    ret = aclnnAdvanceStepGetWorkspaceSize(input1, input2, input3, input4, input5, input6, numseq, numqueries,
                                           blocksize, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAdvanceStepGetWorkspaceSize failed. ERROR: %d\n", ret); cleanup();
              return ret);

    // Allocate device memory according to the workspaceSize calculated by the first-phase API.
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); cleanup(); return ret);
    }

    // Call the second-phase API of aclnnAdvanceStep.
    ret = aclnnAdvanceStep(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAdvanceStep failed. ERROR: %d\n", ret); cleanup(); return ret);

    // 4. (Boilerplate) Synchronously wait for the task execution to finish.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); cleanup(); return ret);

    // 5. Obtain the output value and copy the result on device-side memory to the host side. Modify it according to the API definition of the specific API.
    PrintOutResult(inputShape, &input1DeviceAddr);
    PrintOutResult(inputShape, &input3DeviceAddr);
    PrintOutResult(inputShape, &input4DeviceAddr);
    PrintOutResult(inputShape, &input5DeviceAddr);
    cleanup();
    return 0;
}
```
