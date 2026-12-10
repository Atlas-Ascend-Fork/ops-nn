# aclnnExpandIntoJaggedPermute

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:00:11.267Z pushedAt=2026-11-25T07:56:35.356Z nl=2 -->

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

- **Description**: Expands sparse data permutation indices from the table dimension to the batch dimension. Applicable to use cases where sparse features have different batch sizes across ranks.
- **Formula**:

$$
len = outputOffsets[i+1] - outputOffsets[i]
$$

$$
out[outputOffsets[i]:outputOffsets[i+1]] = arange(inputOffsets[permute[i]],inputOffsets[permute[i]]+len)
$$

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnExpandIntoJaggedPermuteGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation flow. Then call the "aclnnExpandIntoJaggedPermute" API to perform the computation.

```c++
aclnnStatus aclnnExpandIntoJaggedPermuteGetWorkspaceSize(
    const aclTensor *permute,
    const aclTensor *inputOffsets,
    const aclTensor *outputOffsets,
    int64_t          outputSize,
    const aclTensor *out,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```c++
aclnnStatus aclnnExpandIntoJaggedPermute(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnExpandIntoJaggedPermuteGetWorkspaceSize

- **Parameters:**

    <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
    <col style="width: 187px">
    <col style="width: 121px">
    <col style="width: 287px">
    <col style="width: 387px">
    <col style="width: 187px">
    <col style="width: 187px">
    <col style="width: 187px">
    <col style="width: 146px">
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
        <td>permute (const aclTensor *)</td>
        <td>Input</td>
        <td>The input permute in the formula, which represents the table-level permutation index.</td>
        <td>Shape is (inputLen,). For empty-tensor constraints, see Constraints.</td>
        <td>INT32</td>
        <td>ND</td>
        <td>inputLen</td>
        <td>√</td>
    </tr>
    <tr>
        <td>inputOffsets (const aclTensor *)</td>
        <td>Input</td>
        <td>The inputOffsets in the formula, which represents the mutually exclusive offsets of table-level lengths.</td>
        <td>Shape is (inputLen+1,). For value constraints, see Constraints.</td>
        <td>Consistent with permute.</td>
        <td>ND</td>
        <td>inputLen+1</td>
        <td>√</td>
    </tr>
    <tr>
        <td>outputOffsets (const aclTensor *)</td>
        <td>Input</td>
        <td>The outputOffsets in the formula, which represents the mutually exclusive offsets of the target segments in the flattened output space.</td>
        <td>Shape is (inputLen+1,). For value constraints, see Constraints.</td>
        <td>Consistent with permute.</td>
        <td>ND</td>
        <td>inputLen+1</td>
        <td>√</td>
    </tr>
    <tr>
        <td>outputSize (int64_t)</td>
        <td>Input</td>
        <td>Represents the length of the output result.</td>
        <td>Required. Ascend 950PR&950DT: [0, INT32_MAX]; Atlas A3/A2: nonnegative.</td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>out (const aclTensor *)</td>
        <td>Output</td>
        <td>The output in the formula.</td>
        <td>Shape is (outputSize,). For empty-tensor constraints, see Constraints.</td>
        <td>Consistent with permute.</td>
        <td>ND</td>
        <td>outputSize</td>
        <td>Ascend 950PR&950DT: √; Atlas A3/A2: ×</td>
    </tr>
    <tr>
        <td>workspaceSize (uint64_t *)</td>
        <td>Output</td>
        <td>Returns the workspace size to be allocated on the Device side.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>executor (aclOpExecutor **)</td>
        <td>Output</td>
        <td>Returns the op executor, which contains the operator computation flow.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
    </tr>
    </tbody></table>

- **Return value**

    aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

    The first-phase API performs input parameter validation and returns an error in the following scenarios:

    <table style="undefined;table-layout: fixed; width: 1166px"><colgroup>
        <col style="width: 267px">
        <col style="width: 124px">
        <col style="width: 775px">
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
            <td>The required input, required output, or required attribute passed in is a null pointer.</td>
            </tr>
            <tr>
            <td> ACLNN_ERR_PARAM_INVALID </td>
            <td> 161002 </td>
            <td>The data types and data formats of the input and output are not within the supported range.</td>
            </tr>
            <tr>
            <td rowspan="2"> ACLNN_ERR_INNER_TILING_ERROR </td>
            <td rowspan="2"> 561002 </td>
            <td>The shape information of multiple input tensors does not match.</td>
            </tr>
            <tr>
            <td>The shape information between the input attribute and the input tensor does not match.</td>
            </tr>
        </tbody></table>

## aclnnExpandIntoJaggedPermute

- **Parameters:**

    <table style="undefined;table-layout: fixed; width: 1166px"><colgroup>
        <col style="width: 173px">
        <col style="width: 133px">
        <col style="width: 860px">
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
                <td>workspace (void *)</td>
                <td>Input</td>
                <td>The workspace memory address allocated on the Device side.</td>
                </tr>
                <tr>
                <td>workspaceSize (uint64_t)</td>
                <td>Input</td>
                <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnExpandIntoJaggedPermuteGetWorkspaceSize.</td>
                </tr>
                <tr>
                <td>executor (aclOpExecutor *)</td>
                <td>Input</td><td> The op executor, which contains the operator computation flow.</td>
                </tr>
                <tr>
                <td>stream (aclrtStream)</td>
                <td>Input</td>
                <td> Specifies the stream for task execution.</td>
                </tr>
            </tbody>
        </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
  - aclnnExpandIntoJaggedPermute defaults to a deterministic implementation.

1. The shapes of inputOffsets and outputOffsets must be the same.

2. The data types of permute, inputOffsets, outputOffsets, and out must be the same.

3. The first values of inputOffsets and outputOffsets are 0. When permute is non-empty, values are strictly monotonically increasing. The last value of inputOffsets is equal to the input side
   total number of elements, and the last value of outputOffsets is equal to outputSize.

4. Let P be the length of permute. When P=0, outputSize must be 0. When P>0, outputSize must be greater than or equal to P.

5. Empty tensors are allowed only when P is 0: permute and out are empty, inputOffsets and outputOffsets are both
   [0], and outputSize is 0. When P is greater than 0, no input or output tensor may be empty.

6. ND in the parameter table is the internal primary format seen by Tiling. ACLNN normalizes default-format
   metadata such as NCHW to ND. Private formats such as FRACTAL_NZ are not supported.

- Non-contiguous tensors:
  - permute, inputOffsets, and outputOffsets support non-contiguous tensors. The API converts them to contiguous
    tensors before computation.
  <!-- npu="950" id7 -->
  - out supports one-dimensional non-contiguous tensors. The storage offset and element stride must be nonnegative,
    the stride must be greater than 0 when outputSize is greater than 1, and the physical address computed from
    outputSize, storage offset, and stride must not overflow.
  <!-- end id7 -->

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include "aclnnop/aclnn_expand_into_jagged_permute.h"
#include <iostream>
#include <vector>
#include <sys/stat.h>
#include <fstream>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cassert>
#include <iomanip>
#include <unistd.h>
#include "acl/acl.h"
#include "aclnn/acl_meta.h"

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

template <typename T>
bool ReadFile(const std::string &filePath, std::vector<int64_t> shape, std::vector<T>& hostData)
{
    size_t fileSize = 1;
    for (int64_t i : shape){
        fileSize *= i;
    }
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open file" << std::endl;
        return 1;
    }
    // Obtain the file size.
    file.seekg(0, std::ios::end);
    file.seekg(0, std::ios::beg);
    hostData.resize(fileSize);
    if (file.read(reinterpret_cast<char*>(hostData.data()), fileSize * sizeof(T))) {
    } else {
        std::cerr << "Failed to read file" << std::endl;
        return 1;
    }
    file.close();
    return true;
}

template <typename T>
bool WriteFile(const std::string &filePath, int64_t size, std::vector<T>& hostData)
{
    int fd = open(filePath.c_str(), O_RDWR | O_CREAT | O_TRUNC, S_IRUSR | S_IWUSR);
    if (fd < 0) {
        LOG_PRINT("Open file failed. path = %s", filePath.c_str());
        return false;
    }

    size_t writeSize = write(fd, reinterpret_cast<char*>(hostData.data()), size * sizeof(T));
    (void)close(fd);
    if (writeSize != size * sizeof(T)) {
        LOG_PRINT("Write file Failed.");
        return false;
    }

    return true;
}
int PrintOutResult(std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<int32_t> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %d\n", i, resultData[i]);
    }
    return ACL_SUCCESS;
}

int Init(int32_t deviceId, aclrtStream* stream)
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
    // Call aclrtMalloc to allocate device memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host data to device memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
        (void)aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return ret;
    }

    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create an aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    if (*tensor == nullptr) {
        LOG_PRINT("aclCreateTensor failed.\n");
        (void)aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return ACL_ERROR_FAILURE;
    }
    return 0;
}

int main()
{
  // 1. (Boilerplate) Initialize device/stream. See the acl API.
  // Fill in deviceId based on your actual device.
  int32_t deviceId = 0;
  aclrtStream stream = nullptr;
  auto ret = Init(deviceId, &stream);
  if (ret != ACL_SUCCESS) {
    LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
    return ret;
  }

  // 2. Construct the input and output. Customize the construction based on the API.
  std::vector<int64_t> permuteShape = {3};
  std::vector<int64_t>inputOffsetsShape = {4};
  std::vector<int64_t> outputOffsetsShape = {4};
  std::vector<int64_t> outputPermuteShape= {6};
  void* permuteDeviceAddr = nullptr;
  void* inputOffsetsDeviceAddr = nullptr;
  void* outputOffsetsDeviceAddr = nullptr;
  void* outputPermuteDeviceAddr = nullptr;

  aclTensor* permute = nullptr;
  aclTensor* inputOffsets = nullptr;
  aclTensor* outputOffsets = nullptr;
  aclTensor* outputPermute = nullptr;
  int64_t outputSize = 6;

  std::vector<int32_t> permuteHostData = {1, 0, 2};
  std::vector<int32_t> inputOffsetsHostData = {0, 3, 5, 8};
  std::vector<int32_t>outputOffsetsHostData = {0, 2, 4, 6};
  std::vector<int32_t> outputPermuteHostData = {3, 4, 0, 1, 5, 6};

  uint64_t workspaceSize = 0;
  void* workspaceAddr = nullptr;
  aclOpExecutor* executor = nullptr;
  int result = ACL_SUCCESS;
  auto cleanup = [&]() {
    if (permute != nullptr) {
      aclDestroyTensor(permute);
    }
    if (inputOffsets != nullptr) {
      aclDestroyTensor(inputOffsets);
    }
    if (outputOffsets != nullptr) {
      aclDestroyTensor(outputOffsets);
    }
    if (outputPermute != nullptr) {
      aclDestroyTensor(outputPermute);
    }
    if (permuteDeviceAddr != nullptr) {
      (void)aclrtFree(permuteDeviceAddr);
    }
    if (inputOffsetsDeviceAddr != nullptr) {
      (void)aclrtFree(inputOffsetsDeviceAddr);
    }
    if (outputOffsetsDeviceAddr != nullptr) {
      (void)aclrtFree(outputOffsetsDeviceAddr);
    }
    if (outputPermuteDeviceAddr != nullptr) {
      (void)aclrtFree(outputPermuteDeviceAddr);
    }
    if (workspaceAddr != nullptr) {
      (void)aclrtFree(workspaceAddr);
    }
    if (stream != nullptr) {
      (void)aclrtDestroyStream(stream);
    }
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
  };

  do {
    ret = CreateAclTensor(permuteHostData, permuteShape, &permuteDeviceAddr, aclDataType::ACL_INT32, &permute);
    if (ret != ACL_SUCCESS) {
      LOG_PRINT("create permute tensor failed. ERROR: %d\n", ret);
      result = ret;
      break;
    }
    ret = CreateAclTensor(inputOffsetsHostData, inputOffsetsShape, &inputOffsetsDeviceAddr,
                          aclDataType::ACL_INT32, &inputOffsets);
    if (ret != ACL_SUCCESS) {
      LOG_PRINT("create inputOffsets tensor failed. ERROR: %d\n", ret);
      result = ret;
      break;
    }
    ret = CreateAclTensor(outputOffsetsHostData, outputOffsetsShape, &outputOffsetsDeviceAddr,
                          aclDataType::ACL_INT32, &outputOffsets);
    if (ret != ACL_SUCCESS) {
      LOG_PRINT("create outputOffsets tensor failed. ERROR: %d\n", ret);
      result = ret;
      break;
    }

    ret = CreateAclTensor(outputPermuteHostData, outputPermuteShape, &outputPermuteDeviceAddr,
                          aclDataType::ACL_INT32, &outputPermute);
    if (ret != ACL_SUCCESS) {
      LOG_PRINT("create outputPermute tensor failed. ERROR: %d\n", ret);
      result = ret;
      break;
    }

    // 3. Call the CANN operator library API. Change it to the specific API name.

    // Call the first-phase API of aclnnExpandIntoJaggedPermute.
    ret = aclnnExpandIntoJaggedPermuteGetWorkspaceSize(permute, inputOffsets, outputOffsets,
                                                       outputSize, outputPermute, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
      LOG_PRINT("aclnnExpandIntoJaggedPermuteGetWorkspaceSize failed. ERROR: %d\n", ret);
      result = ret;
      break;
    }

    // Allocate device memory based on the workspaceSize computed by the first-phase API.
    if (workspaceSize > 0) {
      ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      if (ret != ACL_SUCCESS) {
        LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
        result = ret;
        break;
      }
    }

    // Call the second-phase API of aclnnExpandIntoJaggedPermute.
    ret = aclnnExpandIntoJaggedPermute(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
      LOG_PRINT("aclnnExpandIntoJaggedPermute failed. ERROR: %d\n", ret);
      result = ret;
      break;
    }

    // 4. (Boilerplate) Synchronously wait for task execution to finish.
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
      LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
      result = ret;
      break;
    }

    // 5. Obtain the output value. Copy the result from device memory to host memory. Modify it based on the specific API definition.
    ret = PrintOutResult(outputPermuteShape, &outputPermuteDeviceAddr);
    if (ret != ACL_SUCCESS) {
      result = ret;
      break;
    }
  } while (false);

  cleanup();
  return result;
}
```
