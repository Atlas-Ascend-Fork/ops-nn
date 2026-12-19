# aclnnMatmulCompressDequant

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：不支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：进行l@r矩阵乘计算时，可先通过msModelSlim工具对r矩阵进行无损压缩，减少r矩阵的内存占用大小，然后通过本接口完成无损解压缩、矩阵乘、反量化计算。
- 计算公式：

  $$
  x2\_unzip = unzip(x2, compressIndex, compressInfo)\\
  result=(x1 @ x2\_unzip + bias)*deqScale
  $$

  其中x2表示r矩阵经过msModelSlim工具进行压缩后的一维数据，compressIndex以及compressInfo表示压缩算法相关的信息，$x2\_unzip$是本接口内部进行无损解压缩后的数据（与原始r矩阵数据一致），压缩和调用本接口的详细使用样例参考[调用示例](#调用示例)。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnMatmulCompressDequantGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnMatmulCompressDequant”接口执行计算。

```cpp
aclnnStatus aclnnMatmulCompressDequantGetWorkspaceSize(
  const aclTensor*   x1,
  const aclTensor*   x2,
  const aclTensor*   compressIndex,
  const aclTensor*   bias,
  const aclTensor*   deqScale,
  const aclTensor*   offsetW,
  int                offsetX,
  const aclIntArray* compressInfo,
  aclTensor*         out,
  uint64_t*          workspaceSize,
  aclOpExecutor**    executor)
```

```cpp
aclnnStatus aclnnMatmulCompressDequant(
  void*           workspace,
  uint64_t        workspaceSize,
  aclOpExecutor*  executor,
  aclrtStream     stream)
```

## aclnnMatmulCompressDequantGetWorkspaceSize

- **参数说明**
  <table style="undefined;table-layout: fixed; width: 1475px"><colgroup>
  <col style="width: 167px">
  <col style="width: 123px">
  <col style="width: 325px">
  <col style="width: 230px">
  <col style="width: 128px">
  <col style="width: 118px">
  <col style="width: 239px">
  <col style="width: 145px">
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
      <td>x1</td>
      <td>输入</td>
      <td>表示矩阵乘的左输入。</td>
      <td>m需小于等于256，k为64的整数倍且大于256。</td>
      <td>INT8</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>表示压缩后的矩阵乘的右输入，为通过msModelSlim工具中weight_compression模块压缩后的输入。</td>
      <td>-</td>
      <td>INT8</td>
      <td>ND</td>
      <td>1</td>
      <td>-</td>
    </tr>
    <tr>
      <td>compressIndex</td>
      <td>输入</td>
      <td>表示矩阵乘右输入的压缩索引表。</td>
      <td>通过示例中的msModelSlim工具获取</td>
      <td>INT8</td>
      <td>ND</td>
      <td>1</td>
      <td>-</td>
    </tr>
    <tr>
      <td>bias</td>
      <td>输入</td>
      <td>参与矩阵乘计算的必选偏置项，不支持空指针传入。</td>
      <td>n为64的整数倍且大于等于128。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>支持一维(n,)或二维(1, n)，其中n为输出矩阵的列数。</td>
      <td>√</td>
    </tr>
    <tr>
      <td>deqScale</td>
      <td>输入</td>
      <td>表示反量化参数。</td>
      <td>Tensor中的值为float通过下述示例中转换后的UINT64数据。</td>
      <td>UINT64</td>
      <td>ND</td>
      <td>二维(1, n)，其中n为输出矩阵的列数。元素总数必须为16的整数倍。</td>
      <td>-</td>
    </tr>
    <tr>
      <td>offsetW</td>
      <td>输入</td>
      <td>标量，表示矩阵乘右输入的偏移量。</td>
      <td>当前仅支持空指针传入。</td>
      <td>INT8</td>
      <td>-</td>
      <td>与x2_unzip一致。</td>
      <td>-</td>
    </tr>
    <tr>
      <td>offsetX</td>
      <td>输入</td>
      <td>标量，表示矩阵乘左输入的偏移量。</td>
      <td>当前仅支持0。</td>
      <td>INT32</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>compressInfo</td>
      <td>输入</td>
      <td>整型数据列表，数据类型为INT64，其中包括压缩块信息tilingK、tilingN（通过msModelSlim工具中weight_compression模块压缩后获取，分别表示压缩前shape(n, k)在k方向和n方向上一个基本压缩块的大小），压缩前x2矩阵原始shape（shape为2维，用(n, k)表示），以及压缩块遍历方向的标识。其中tilingK和tilingN仅支持取值为8。</td>
      <td>-</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>计算输出。</td>
      <td>-</td>
      <td>FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>出参</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>出参</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1475px"><colgroup>
  <col style="width: 300px">
  <col style="width: 200px">
  <col style="width: 975px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的x1、x2、compressIndex、bias、deqScale、compressInfo或out是空指针。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>x1、x2、compressIndex、bias、deqScale或out的数据类型不在支持范围内。</td>
    </tr>
    <tr>
      <td>x1不是二维、x2不是一维，或x1的K维大小与compressInfo中的K不一致。</td>
    </tr>
    <tr>
      <td>deqScale的元素总数不是16的整数倍。</td>
    </tr>
  </tbody>
  </table>

## aclnnMatmulCompressDequant

- **参数说明**
  <table style="undefined;table-layout: fixed; width: 1475px"><colgroup>
  <col style="width: 300px">
  <col style="width: 200px">
  <col style="width: 975px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnMatmulCompressDequantGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 调用前请先确认产品支持情况。若当前产品没有对应的算子内核，获取workspace大小时可能失败。
- 参数校验通过后，若x1或x2为空Tensor，执行时将out的所有元素置零。若out为空Tensor，则不写入数据。

- 确定性计算：
  - aclnnMatmulCompressDequant默认确定性实现。

## 调用示例

- **准备压缩前的数据**

  假设通过脚本gen_data.py生成输入数据，示例如下，仅供参考：

  ```python
  import numpy as np
  import os
  import sys
  from numpy import random

  def write2file(data, path):
    with open(path, 'wb') as f:
        data.tofile(f)

  if not os.path.exists("./data"):
      os.mkdir("./data")

  if len(sys.argv) != 4:
    print("Usage: python gen_data.py m k n")
    sys.exit(1)

  m = int(sys.argv[1])
  k = int(sys.argv[2])
  n = int(sys.argv[3])

  if m <= 0 or k <= 0 or n <= 0:
    print("Error: m, k and n must be positive integers.")
    sys.exit(1)

  # 随机生成矩阵mat1，shape为(m,k )
  mat1 = random.randn(m, k).astype(np.int8)
  write2file(mat1, "./data/mat1.bin")

  # 随机生成矩阵mat2，shape为(n, k)
  mat2 = random.randint(0, 100, size=(n, k)).astype(np.int8)
  np.save("./data/weight.npy", {'weight': mat2})
  os.chmod("./data/weight.npy", 0o0640)

  # 生成output
  output = np.random.randn(m, n).astype(np.float16)
  write2file(output, "./data/output.bin")

  # 生成bias
  bias = random.randint(0, 100, size=n).astype(np.int32)
  write2file(bias, "./data/bias.bin")

  # 生成deq_scale
  deq_scale = random.randn(n).astype(np.float32)
  write2file(deq_scale, "./data/deqScale_ori.bin")
  deq_scale_int64 = np.fromfile("./data/deqScale_ori.bin", dtype=np.int32).astype(np.int64)
  deq_scale_int64.tofile("./data/deqScale.bin")
  ```

  执行gen_data.py，假设mat1和mat2的shape入参为m=256、k=1024、n=1024。

  ```shell
  python3 gen_data.py 256 1024 1024
  ```

- **对数据进行预处理**

  - **原始权重通过msModelSlim压缩工具生成压缩后的x2、compressIndex以及compressInfo**

    使用以下接口时，需对CANN包中msModelSlim压缩工具进行编译，具体操作参考[GitCode msModelSlim仓](https://gitcode.com/Ascend/msmodelslim)中docs/zh/user_guide/traditional_quantization_v0目录下的foundation_model_compression.md中第5条，权重压缩基本使用流程。

    ```python
    from msmodelslim.pytorch.weight_compression import CompressConfig, Compressor

    compress_config = CompressConfig(do_pseudo_sparse=False, sparse_ratio=1)
    weight_path = "./data/weight.npy"  # gen_data.py生成的权重文件路径
    compressor = Compressor(compress_config, weight_path=weight_path)

    compress_weight, compress_index, compress_info = compressor.run()
    # 压缩后的权重，对应aclnnMatmulCompressDequantGetWorkspaceSize接口的x2
    compressor.export(compress_weight, './data/weight')  # export 会在'./data/weight'目录下生成weight.dat，即'./data/weight/weight.dat'
    # 压缩权重的索引，对应aclnnMatmulCompressDequantGetWorkspaceSize接口的compressIndex
    compressor.export(compress_index, './data/index')
    # 压缩数据的相关信息，对应aclnnMatmulCompressDequantGetWorkspaceSize接口的compressInfo
    compressor.export(compress_info, './data/compress_info')
    ```

  - **将原始float类型的反量化参数deqScale进行转换，得到aclnn接口需要的UINT64数据**

    deqScale原始为float类型，以INT32读取并转换为INT64。

    ```python
    import numpy as np
    data = np.fromfile('./data/deqScale_ori.bin', dtype=np.int32).astype(np.int64)
    data.tofile('./data/deqScale.bin')
    ```

- **调用aclnn接口运算**

  示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <iostream>
#include <vector>
#include <acl/acl.h>
#include <aclnnop/aclnn_matmul_compress_dequant.h>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <unistd.h>
#include <sys/stat.h>
#include <stdio.h>
#include <cstdlib>
#include <string>

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // 固定写法，资源初始化
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

int ReadBinFileNNop(const std::string& filePath, void* buffer, size_t bufferSize) {
  struct stat info {};
  CHECK_RET(stat(filePath.c_str(), &info) == 0 && S_ISREG(info.st_mode),
            LOG_PRINT("Invalid input file: %s\n", filePath.c_str()); return -1);
  std::ifstream file(filePath, std::ios::binary | std::ios::ate);
  const std::streamoff length = file.tellg();
  CHECK_RET(file && length > 0 && length <= std::numeric_limits<std::streamsize>::max() &&
            static_cast<uintmax_t>(length) == bufferSize,
            LOG_PRINT("Unexpected file size: %s\n", filePath.c_str()); return -1);
  file.seekg(0, std::ios::beg);
  file.read(static_cast<char*>(buffer), static_cast<std::streamsize>(length));
  CHECK_RET(file && file.gcount() == length, LOG_PRINT("Failed to read %s\n", filePath.c_str()); return -1);
  return ACL_SUCCESS;
}

int CreateAclTensor(const std::string& filePath, const std::vector<int64_t>& shape, int typeSize,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
  const size_t size = GetShapeSize(shape) * static_cast<size_t>(typeSize);
  void* host = nullptr;
  auto ret = aclrtMallocHost(&host, size);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMallocHost failed. ERROR: %d\n", ret); return ret);
  std::unique_ptr<void, decltype(&aclrtFreeHost)> hostGuard(host, aclrtFreeHost);
  ret = ReadBinFileNNop(filePath, host, size);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  void* device = nullptr;
  ret = aclrtMalloc(&device, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  std::unique_ptr<void, decltype(&aclrtFree)> deviceGuard(device, aclrtFree);
  ret = aclrtMemcpy(device, size, host, size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> strides(shape.size(), 1);
  for (size_t i = shape.size(); i > 1; --i) {
    strides[i - 2] = shape[i - 1] * strides[i - 1];
  }
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, ACL_FORMAT_ND,
                            shape.data(), shape.size(), device);
  CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return -1);
  *deviceAddr = deviceGuard.release();
  return ACL_SUCCESS;
}

int main(int argc, char* argv[]) {
  // 1.（固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  if (argc != 6) {
    std::cerr << "Error: Invalid number of arguments. Usage: <program> m k n wCompressedSize indexSize" << std::endl;
    return -1;
  }

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  int m = atoi(argv[1]);
  int k = atoi(argv[2]);
  int n = atoi(argv[3]);
  // wShape是右矩阵压缩后数据的大小
  int wCompressedSize = atoi(argv[4]);
  // indexShape是压缩索引数据的大小
  int indexSize = atoi(argv[5]);

  if (m <= 0 || k <= 0 || n <= 0 || wCompressedSize <= 0 || indexSize <= 0) {
    std::cerr << "Error: m, k, n, wCompressedSize and indexSize must be positive integers." << std::endl;
    return -1;
  }

  std::vector<int64_t> mat1Shape = {m, k};
  std::vector<int64_t> mat2CompressedShape = {wCompressedSize};
  std::vector<int64_t> indexShape = {indexSize};
  std::vector<int64_t> biasShape = {n};
  std::vector<int64_t> deqScaleShape = {1, n};
  std::vector<int64_t> outputShape = {m, n};

  std::vector<int64_t> compressInfoHostData = {8, 8, k, n, 1};

  void* mat1DeviceAddr = nullptr;
  void* mat2CompressedDeviceAddr = nullptr;
  void* indexDeviceAddr = nullptr;
  void* biasDeviceAddr = nullptr;
  void* deqScaleDeviceAddr = nullptr;
  void* outputDeviceAddr = nullptr;

  aclTensor* mat1 = nullptr;
  aclTensor* mat2Compressed = nullptr;
  aclTensor* index = nullptr;
  aclTensor* bias = nullptr;
  aclTensor* deqScale = nullptr;
  aclTensor* output = nullptr;
  aclIntArray* compressInfo = nullptr;

  std::string rootPath = "./data/";

  // 创建mat1 aclTensor
  std::string mat1FilePath = rootPath + "mat1.bin";
  ret = CreateAclTensor(mat1FilePath, mat1Shape, sizeof(int8_t), &mat1DeviceAddr, aclDataType::ACL_INT8, &mat1);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create mat1 tensor failed. ERROR: %d\n", ret); return ret);
  // 创建mat2Compressed aclTensor
  std::string mat2FilePath = rootPath + "weight/weight.dat";
  ret = CreateAclTensor(mat2FilePath, mat2CompressedShape, sizeof(int8_t), &mat2CompressedDeviceAddr,
                        aclDataType::ACL_INT8, &mat2Compressed);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create mat2 tensor failed. ERROR: %d\n", ret); return ret);
  // 创建index aclTensor
  std::string indexFilePath = rootPath + "index/weight.dat";
  ret = CreateAclTensor(indexFilePath, indexShape, sizeof(int8_t), &indexDeviceAddr, aclDataType::ACL_INT8, &index);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create index tensor failed. ERROR: %d\n", ret); return ret);
  // 创建bias aclTensor
  std::string biasFilePath = rootPath + "bias.bin";
  ret = CreateAclTensor(biasFilePath, biasShape, sizeof(int32_t), &biasDeviceAddr, aclDataType::ACL_INT32, &bias);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create bias tensor failed. ERROR: %d\n", ret); return ret);
  // 创建deqScale aclTensor
  std::string deqScaleFilePath = rootPath + "deqScale.bin";
  ret = CreateAclTensor(deqScaleFilePath, deqScaleShape, sizeof(int64_t), &deqScaleDeviceAddr, aclDataType::ACL_UINT64,
                        &deqScale);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create deqScale tensor failed. ERROR: %d\n", ret); return ret);
  // 创建compressInfo
  compressInfo = aclCreateIntArray(compressInfoHostData.data(), compressInfoHostData.size());
  // 创建out aclTensor
  std::string outputFilePath = rootPath + "output.bin";
  ret = CreateAclTensor(outputFilePath, outputShape, 2, &outputDeviceAddr, aclDataType::ACL_FLOAT16, &output);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create output tensor failed. ERROR: %d\n", ret); return ret);

  int32_t offsetX = 0;

  // 3. 调用CANN算子库API，需要修改为具体的API名称
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 调用aclnnMatmulCompressDequantGetWorkspaceSize第一段接口
  ret = aclnnMatmulCompressDequantGetWorkspaceSize(mat1, mat2Compressed, index, bias, deqScale, nullptr, offsetX, compressInfo, output, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMatmulCompressDequantGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // 调用aclnnMatmulCompressDequant第二段接口
  ret = aclnnMatmulCompressDequant(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMatmulCompressDequant failed. ERROR: %d\n", ret); return ret);

  // 4.（固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  auto size = GetShapeSize(outputShape);
  std::vector<aclFloat16> resultData(size, aclFloatToFloat16(0.0F));
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outputDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, aclFloat16ToFloat(resultData[i]));
  }

  // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
  aclDestroyTensor(mat1);
  aclDestroyTensor(mat2Compressed);
  aclDestroyTensor(index);
  aclDestroyTensor(bias);
  aclDestroyTensor(deqScale);
  aclDestroyTensor(output);
  aclDestroyIntArray(compressInfo);

  // 7.释放硬件资源，需要根据具体API的接口定义修改
  aclrtFree(mat1DeviceAddr);
  aclrtFree(mat2CompressedDeviceAddr);
  aclrtFree(indexDeviceAddr);
  aclrtFree(biasDeviceAddr);
  aclrtFree(deqScaleDeviceAddr);
  aclrtFree(outputDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
