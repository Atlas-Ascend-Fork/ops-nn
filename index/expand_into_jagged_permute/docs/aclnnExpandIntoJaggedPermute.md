# aclnnExpandIntoJaggedPermute

## 产品支持情况

<!-- npu="960" id8 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id8 -->
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- **接口功能**：将稀疏数据置换索引从表级别扩展到批次级别，适用于稀疏特征在不同rank中具有不同批次大小的情况。
- **计算公式**：

$$
len = outputOffsets[i+1] - outputOffsets[i]
$$

$$
out[outputOffsets[i]:outputOffsets[i+1]] = arange(inputOffsets[permute[i]],inputOffsets[permute[i]]+len)
$$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnExpandIntoJaggedPermuteGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnExpandIntoJaggedPermute”接口执行计算。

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

- **参数说明：**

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
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
        <th>使用说明</th>
        <th>数据类型</th>
        <th>数据格式</th>
        <th>维度(shape)</th>
        <th>非连续Tensor</th>
    </tr></thead>
    <tbody>
    <tr>
        <td>permute（const aclTensor *）</td>
        <td>输入</td>
        <td>公式中的输入permute，代表表级别的置换索引。</td>
        <td>shape为(inputLen,)，空Tensor约束见约束说明。</td>
        <td>INT32</td>
        <td>ND</td>
        <td>inputLen</td>
        <td>√</td>
    </tr>
    <tr>
        <td>inputOffsets（const aclTensor *）</td>
        <td>输入</td>
        <td>公式中的inputOffsets，代表表级别长度的互斥偏移量。</td>
        <td>shape为(inputLen+1,)，值约束见约束说明。</td>
        <td>与permute一致。</td>
        <td>ND</td>
        <td>inputLen+1</td>
        <td>√</td>
    </tr>
    <tr>
        <td>outputOffsets（const aclTensor *）</td>
        <td>输入</td>
        <td>公式中的outputOffsets，表示目标段在展平输出空间中的互斥偏移量。</td>
        <td>shape为(inputLen+1,)，值约束见约束说明。</td>
        <td>与permute一致。</td>
        <td>ND</td>
        <td>inputLen+1</td>
        <td>√</td>
    </tr>
    <tr>
        <td>outputSize（int64_t）</td>
        <td>输入</td>
        <td>代表输出结果的长度。</td>
        <td>必选。Ascend 950PR&950DT：[0, INT32_MAX]；Atlas A3/A2：非负。</td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>out（const aclTensor *）</td>
        <td>输出</td>
        <td>公式中的输出。</td>
        <td>shape为(outputSize,)，空Tensor约束见约束说明。</td>
        <td>与permute一致。</td>
        <td>ND</td>
        <td>outputSize</td>
        <td>Ascend 950PR&950DT：√；Atlas A3/A2：×</td>
    </tr>
    <tr>
        <td>workspaceSize（uint64_t *）</td>
        <td>输出</td>
        <td>返回需要在Device侧申请的workspace大小。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>executor（aclOpExecutor **）</td>
        <td>输出</td>
        <td>返回op执行器，包含了算子计算流程。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
    </tr>
    </tbody></table>

- **返回值：**

    aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

    第一段接口完成入参校验，出现以下场景时报错：

    <table style="undefined;table-layout: fixed; width: 1166px"><colgroup>
        <col style="width: 267px">
        <col style="width: 124px">
        <col style="width: 775px">
        </colgroup>
        <thead>
            <tr>
            <th>返回值</th>
            <th>错误码</th>
            <th>描述</th>
            </tr>
        </thead>
        <tbody>
            <tr>
            <td> ACLNN_ERR_PARAM_NULLPTR </td>
            <td> 161001 </td>
            <td>传入的必选输入、必选输出或者必选属性，是空指针。</td>
            </tr>
            <tr>
            <td> ACLNN_ERR_PARAM_INVALID </td>
            <td> 161002 </td>
            <td>输入和输出的数据类型和数据格式不在支持的范围之内。</td>
            </tr>
            <tr>
            <td rowspan="2"> ACLNN_ERR_INNER_TILING_ERROR </td>
            <td rowspan="2"> 561002 </td>
            <td>多个输入Tensor之间的shape信息不匹配。</td>
            </tr>
            <tr>
            <td>输入属性和输入Tensor之间的shape信息不匹配。</td>
            </tr>
        </tbody></table>

## aclnnExpandIntoJaggedPermute

- **参数说明：**

    <table style="undefined;table-layout: fixed; width: 1166px"><colgroup>
        <col style="width: 173px">
        <col style="width: 133px">
        <col style="width: 860px">
        </colgroup>
            <thead>
                <tr>
                <th>参数名</th>
                <th>输入/输出</th>
                <th>描述</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                <td>workspace（void *）</td>
                <td>输入</td>
                <td>在Device侧申请的workspace内存地址。</td>
                </tr>
                <tr>
                <td>workspaceSize（uint64_t）</td>
                <td>输入</td>
                <td>在Device侧申请的workspace大小，由第一段接口aclnnExpandIntoJaggedPermuteGetWorkspaceSize获取。</td>
                </tr>
                <tr>
                <td>executor（aclOpExecutor *）</td>
                <td>输入</td><td> op执行器，包含了算子计算流程。</td>
                </tr>
                <tr>
                <td>stream（aclrtStream）</td>
                <td>输入</td>
                <td> 指定执行任务的Stream。</td>
                </tr>
            </tbody>
        </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：
  - aclnnExpandIntoJaggedPermute默认确定性实现。

1. inputOffsets、outputOffsets的shape要相同。

2. permute、inputOffsets、outputOffsets、out的数据类型需要相同。

3. inputOffsets、outputOffsets首值为0；permute非空时严格单调递增；inputOffsets末值等于输入侧总元素数，outputOffsets最后一个值等于outputSize。

4. 设P为permute的长度。P=0时outputSize必须为0；P>0时outputSize必须大于等于P。

5. 空Tensor仅允许P=0场景：permute和out为空，inputOffsets和outputOffsets均为[0]，outputSize为0；P>0时所有输入和输出不允许为空Tensor。

6. 参数表中的ND为进入Tiling后的内部主格式；ACLNN将NCHW等默认格式元数据规范化为ND，不支持FRACTAL_NZ等私有格式。

- 非连续Tensor：
  - permute、inputOffsets、outputOffsets支持非连续Tensor，接口计算前转换为连续Tensor。
  <!-- npu="950" id7 -->
  - out支持一维非连续Tensor；storage offset和元素stride必须非负，outputSize大于1时stride必须大于0，且按outputSize、storage offset和stride计算的物理地址不得溢出。
  <!-- end id7 -->

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```c++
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
    size_t elementCount = 1;
    for (int64_t i : shape){
        elementCount *= i;
    }
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "无法打开文件" << std::endl;
        return false;
    }
    hostData.resize(elementCount);
    if (!file.read(reinterpret_cast<char*>(hostData.data()), elementCount * sizeof(T))) {
        std::cerr << "读取文件失败" << std::endl;
        return false;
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
    // 固定写法，资源初始化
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
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
        (void)aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return ret;
    }

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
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
  // 1.（固定写法）device/stream初始化,参考acl API
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream = nullptr;
  auto ret = Init(deviceId, &stream);
  if (ret != ACL_SUCCESS) {
    LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
    return ret;
  }

  // 2. 构造输入与输出,需要根据API的接口自定义构造
  std::vector<int64_t> permuteShape = {3};
  std::vector<int64_t>inputOffsetsShape = {4};
  std::vector<int64_t> outputOffsetsShape = {4};
  std::vector<int64_t> outShape = {6};
  void* permuteDeviceAddr = nullptr;
  void* inputOffsetsDeviceAddr = nullptr;
  void* outputOffsetsDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;

  aclTensor* permute = nullptr;
  aclTensor* inputOffsets = nullptr;
  aclTensor* outputOffsets = nullptr;
  aclTensor* out = nullptr;
  int64_t outputSize = 6;

  std::vector<int32_t> permuteHostData = {1, 0, 2};
  std::vector<int32_t> inputOffsetsHostData = {0, 3, 5, 8};
  std::vector<int32_t>outputOffsetsHostData = {0, 2, 4, 6};
  std::vector<int32_t> outHostData = {3, 4, 0, 1, 5, 6};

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
    if (out != nullptr) {
      aclDestroyTensor(out);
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
    if (outDeviceAddr != nullptr) {
      (void)aclrtFree(outDeviceAddr);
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

    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_INT32, &out);
    if (ret != ACL_SUCCESS) {
      LOG_PRINT("create out tensor failed. ERROR: %d\n", ret);
      result = ret;
      break;
    }

    // 3. 调用CANN算子库API,需要修改为具体的API名称

    // 调用aclnnExpandIntoJaggedPermute第一段接口
    ret = aclnnExpandIntoJaggedPermuteGetWorkspaceSize(permute, inputOffsets, outputOffsets,
                                                       outputSize, out, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
      LOG_PRINT("aclnnExpandIntoJaggedPermuteGetWorkspaceSize failed. ERROR: %d\n", ret);
      result = ret;
      break;
    }

    // 根据第一段接口计算出的workspaceSize申请device内存
    if (workspaceSize > 0) {
      ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      if (ret != ACL_SUCCESS) {
        LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
        result = ret;
        break;
      }
    }

    // 调用aclnnExpandIntoJaggedPermute第二段接口
    ret = aclnnExpandIntoJaggedPermute(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
      LOG_PRINT("aclnnExpandIntoJaggedPermute failed. ERROR: %d\n", ret);
      result = ret;
      break;
    }

    // 4.（固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
      LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
      result = ret;
      break;
    }

    // 5.获取输出的值,将device侧内存上的结果拷贝至host侧,需要根据具体API的接口定义修改
    ret = PrintOutResult(outShape, &outDeviceAddr);
    if (ret != ACL_SUCCESS) {
      result = ret;
      break;
    }
  } while (false);

  cleanup();
  return result;
}
```
