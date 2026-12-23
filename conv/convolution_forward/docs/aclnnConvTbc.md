# aclnnConvTbc

## 产品支持情况

<!-- npu="960" id9 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id9 -->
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

- 接口功能：实现输入输出维度为 **H**（时间或空间维度）、**N**（批次）、**C**（通道）的一维卷积。
- 计算公式：
  假定输入（self）的shape是($H_{\text{in}},N,C_{\text{in}}$)，输出（output）的shape是($H_{\text{out}},N,C_{\text{out}}$)，那输出将被表示为：

  $$
  output_{H_i,N_j,C_{\text{out}_k}} = bias(C_{\text{out}_k}) + \sum_{m = 0}^{K - 1} \sum_{c = 0}^{C_{\text{in}} - 1} weight(m, c, C_{\text{out}_k}) \cdot self(H_i + m - pad, N_j, c)
  $$

  其中$N$表示批次大小（batch size），$C_{\text{in}}$和$C_{\text{out}}$分别表示输入、输出通道数，$H_{\text{in}}$和$H_{\text{out}}$分别表示输入、输出在时间或空间维度上的长度，且$H_{\text{out}} = H_{\text{in}} + 2 \times pad - K + 1$；$K$表示卷积核在时间或空间维度上的长度，$pad$表示H维度前后两侧填充的个数；$\text{weight}(m,c,C_{\text{out}k})$表示卷积核第$m$个位置上第$c$个输入通道与第$C_{\text{out}k}$个输出通道之间的卷积权重，$\text{bias}(C_{\text{out}k})$表示第$C_{\text{out}k}$个输出通道的偏置；$H_i$、$N_j$和$C_{\text{out}k}$分别表示输出在时间或空间维度上的索引、批次索引和输出通道索引。当$H_i + m - pad$超出$[0, H_{\text{in}})$范围时，$\text{self}(H_i + m - pad, N_j, c)$按0处理（即补零填充）。

## 函数原型

每个算子分为<a href="../../../docs/zh/context/two_phase_api.md">两段式接口</a>，必须先调用aclnnConvTbcGetWorkspaceSize接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用aclnnConvTbc接口执行计算。

```cpp
aclnnStatus aclnnConvTbcGetWorkspaceSize(
    const aclTensor       *self,
    const aclTensor       *weight,
    const aclTensor       *bias,
    const int64_t          pad,
    aclTensor             *output,
    int8_t                 cubeMathType,
    uint64_t              *workspaceSize,
    aclOpExecutor         **executor)
```

```cpp
aclnnStatus aclnnConvTbc(
    void            *workspace,
    const uint64_t   workspaceSize,
    aclOpExecutor   *executor,
    aclrtStream     stream)
```

## aclnnConvTbcGetWorkspaceSize

- **参数说明**

  <table>
  <tr>
  <th style="width:220px">参数名</th>
  <th style="width:120px">输入/输出</th>
  <th style="width:300px">描述</th>
  <th style="width:400px">使用说明</th>
  <th style="width:212px">数据类型</th>
  <th style="width:100px">数据格式</th>
  <th style="width:100px">维度（shape）</th>
  <th style="width:145px">非连续Tensor</th>
  </tr>
  <tr>
  <td>self（aclTensor*）</td>
  <td>输入</td>
  <td>公式中的self，表示卷积输入。</td>
  <td><ul>
  <li>支持空Tensor。</li>
  <li>数据类型与weight的数据类型需满足数据类型推导规则（参见<a href="../../../docs/zh/context/deduction_relationship.md">互推导关系</a>）。</li>
  <li>shape为（H<sub>in</sub>,N,C<sub>in</sub>）。</li>
  <li>H≥0，N≥0，C<sub>in</sub>≥0。</li>
  </ul></td>
  <td>FLOAT、FLOAT16、BFLOAT16、HIFLOAT8</td>
  <td>ND、NCL</td>
  <td>3</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>weight（aclTensor*）</td>
  <td>输入</td>
  <td>公式中的weight，表示卷积权重。</td>
  <td><ul>
  <li>支持空Tensor。</li>
  <li>数据类型与self的数据类型需满足数据类型推导规则（参见<a href="../../../docs/zh/context/deduction_relationship.md">互推导关系</a>）。</li>
  <li>shape为（K,C<sub>in</sub>,C<sub>out</sub>）。</li>
  <li>K≥1，C<sub>in</sub>≥0，C<sub>out</sub>≥0。</li>
  </ul></td>
  <td>FLOAT、FLOAT16、BFLOAT16、HIFLOAT8</td>
  <td>ND、NCL</td>
  <td>3</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>bias（aclTensor*）</td>
  <td>输入</td>
  <td>公式中的bias，表示卷积偏置。</td>
  <td><ul>
  <li>数据类型与self、weight一致。</li>
  <li>一维，长度等于输出通道数C<sub>out</sub>（即weight的第三个维度），不允许传入空指针。</li>
  </ul></td>
  <td>FLOAT、FLOAT16、BFLOAT16</td>
  <td>ND</td>
  <td>1</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>pad（int64_t）</td>
  <td>输入</td>
  <td>表示H维度上左右的填充个数。</td>
  <td>大小应在 [0,255] 的范围内。</td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>output（aclTensor*）</td>
  <td>输出</td>
  <td>表示卷积输出。</td>
  <td><ul>
  <li>支持空Tensor。</li>
  <li>数据类型与self一致。</li>
  <li>shape为（H<sub>out</sub>,N,C<sub>out</sub>）。</li>
  <li>通道数等于输出通道数C<sub>out</sub>（即weight的第三个维度），其他维度≥0。</li>
  </ul></td>
  <td>FLOAT、FLOAT16、BFLOAT16、HIFLOAT8</td>
  <td>ND、NCL</td>
  <td>3</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>cubeMathType（int8_t）</td>
  <td>输入</td>
  <td>用于判断Cube单元应该使用哪种计算逻辑进行运算。</td>
  <td>
  <ul><li> 0（KEEP_DTYPE）：保持输入数据类型进行计算。</li></ul>
  <ul><li> 1（ALLOW_FP32_DOWN_PRECISION）：允许FLOAT降低精度计算，提升性能。</li></ul>
  <ul><li> 2（USE_FP16）：使用FLOAT16精度进行计算。</li></ul>
  <ul><li> 3（USE_HF32）：使用HFLOAT32（混合精度）进行计算。</li></ul>
  </td>
  <td>INT8</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>workspaceSize（uint64_t*）</td>
  <td>输出</td>
  <td>返回需要在Device侧申请的workspace大小。</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>executor（aclOpExecutor**）</td>
  <td>输出</td>
  <td>返回op执行器，包含算子计算流程。</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见 <a href="../../../docs/zh/context/aclnn_return_code.md">aclnn返回码</a>。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1430px"><colgroup>
    <col style="width:250px">
    <col style="width:130px">
    <col style="width:1050px">
    </colgroup>
   <thead>
  <tr>
  <td>返回值</td>
  <td>错误码</td>
  <td>描述</td>
  </tr></thead>
  <tr>
  <td align="left">ACLNN_ERR_PARAM_NULLPTR</td>
  <td align="left">161001</td>
  <td align="left">传入的指针类型入参是空指针。</td>
  </tr>
  <tr>
  <td rowspan="10" align="left">ACLNN_ERR_PARAM_INVALID</td>
  <td rowspan="10" align="left">161002</td>
  <td align="left">self、weight、bias、output的数据类型和格式不在支持的范围内。</td>
  </tr>
  <tr><td align="left">self、weight、output数据类型不一致。</td></tr>
  <tr><td align="left">cubeMathType不在支持范围内（仅支持0~3）。</td></tr>
  <tr><td align="left">output的shape不满足InferShape结果。</td></tr>
  <tr><td align="left">output的shape中存在小于0的情况。</td></tr>
  <tr><td align="left">self的dim不为3。</td></tr>
  <tr><td align="left">weight的dim不为3。</td></tr>
  <tr><td align="left">bias的dim不为1。</td></tr>
  <tr><td align="left">self的第三个维度值（C<sub>in</sub>）不等于weight的第二个维度值（C<sub>in</sub>）。</td></tr>
  <tr><td align="left">bias的长度不等于weight的输出通道数C<sub>out</sub>（即weight的第三个维度）。</td></tr>
  <tr>
  <td align="left">ACLNN_ERR_INNER_NULLPTR</td>
  <td align="left">561103</td>
  <td align="left">API内部校验错误，通常由于输入数据或属性的规格不在支持的范围之内导致。</td>
  </tr>
  <tr>
  <td align="left">ACLNN_ERR_RUNTIME_ERROR</td>
  <td align="left">361001</td>
  <td align="left">API调用NPU Runtime的接口异常，如SocVersion不支持。</td>
  </tr>
  </table>

## aclnnConvTbc

- **参数说明**

  <table>
  <tr>
  <th style="width:120px">参数名</th>
  <th style="width:80px">输入/输出</th>
  <th>描述</th>
  </tr>
  <tr>
  <td>workspace</td>
  <td>输入</td>
  <td>在Device侧申请的workspace内存地址。</td>
  </tr>
  <tr>
  <td>workspaceSize</td>
  <td>输入</td>
  <td>在Device侧申请的workspace大小，由第一段接口aclnnConvTbcGetWorkspaceSize获取。</td>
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
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见 <a href="../../../docs/zh/context/aclnn_return_code.md">aclnn返回码</a>。

## 约束说明

- 确定性计算
  - aclnnConvTbc默认确定性实现。

<!-- npu="A3,910b" id7 -->
- Atlas A2系列产品、Atlas A3系列产品支持的约束类型如下：
  - self、weight：
    - self、weight数据类型不支持HIFLOAT8。
    - self支持H、N、C维度大于等于0。
    - weight支持C<sub>in</sub>、C<sub>out</sub>维度大于等于0，K维度（卷积核大小）大于0。
  - bias：
    - 数据格式无强校验，可传入ND、NCL等格式，但shape和维度大小仍需满足约束。
  - output：
    - output支持H、N、C维度大于等于0（等于0的场景仅在self的H、N或C维度等于0时支持）。
  - cubeMathType：
    - 为0（KEEP_DTYPE）时，当输入是FLOAT暂不支持。
    - 为1（ALLOW_FP32_DOWN_PRECISION）时，当输入是FLOAT允许转换为HFLOAT32计算。
    - 为2（USE_FP16）时，当输入是BFLOAT16不支持该选项。
    - 为3（USE_HF32）时，当输入是FLOAT转换为HFLOAT32计算。
<!-- end id7 -->
<!-- npu="950,960" id8 -->
- Ascend 950PR&950DT系列产品、Ascend 960DT系列产品支持的约束类型如下：
  - self、weight：
    - self支持H、N、C维度大于等于0（H等于0的场景仅在output推导的H维度也等于0时支持）。
    - weight支持C<sub>in</sub>、C<sub>out</sub>维度大于等于0（C<sub>out</sub>等于0的场景仅在bias的C<sub>out</sub>维度和output的C维度也等于0时支持；C<sub>in</sub>维度大小的支持情况与self的C维度一致），K维度的大小应该在 [1,255] 的范围内。
  - bias：
    - 当self数据类型为HIFLOAT8时，bias数据类型最终会转成FLOAT参与计算。
  - output：
    - 支持H、N维度大于等于0，支持C维度大于等于0（等于0的场景仅在weight的C<sub>out</sub>维度等于0时支持）。
    - H维度等于0的场景仅在self的H维度等于0时支持。
  - cubeMathType：
    - 为1（ALLOW_FP32_DOWN_PRECISION）时，当输入是FLOAT允许转换为HFLOAT32计算。
    - 为2（USE_FP16）时，当输入是BFLOAT16不支持该选项。
    - 为3（USE_HF32）时，当输入是FLOAT转换为HFLOAT32计算。
  - 其他约束：
    - 非空Tensor场景下，self、weight、bias、output的shape中每一组Tensor的每一维大小都应在[1,1000000]，其中self、output的H维度最大支持到10000000。
<!-- end id8 -->

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_convolution.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define CHECK_FREE_RET(cond, return_expr) \
  do {                                    \
    if (!(cond)) {                        \
      Finalize(deviceId, stream);         \
      return_expr;                        \
    }                                     \
  } while (0)

#define LOG_PRINT(message, ...)      \
  do {                               \
    printf(message, ##__VA_ARGS__);  \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shape_size = 1;
  for (auto i: shape) {
    shape_size *= i;
  }
  return shape_size;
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

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor, aclFormat dataFormat) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // 调用aclrtMalloc申请device侧内存
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

  // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // 计算连续tensor的strides
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // 调用aclCreateTensor接口创建aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, dataFormat,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

void Finalize(int32_t deviceId, aclrtStream& stream)
{
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
}

int aclnnConvTbcTest(int32_t deviceId, aclrtStream& stream)
{
  auto ret = Init(deviceId, &stream);
  // check根据自己的需要处理
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  std::vector<int64_t> shapeInput = {2, 2, 3};
  std::vector<int64_t> shapeWeight = {3, 3, 4};
  std::vector<int64_t> shapeBias = {4};
  std::vector<int64_t> shapeResult = {2, 2, 4};

  void* deviceDataA = nullptr;
  void* deviceDataB = nullptr;
  void* deviceDataC = nullptr;
  void* deviceDataResult = nullptr;

  aclTensor* input = nullptr;
  aclTensor* weight = nullptr;
  aclTensor* bias = nullptr;
  aclTensor* result = nullptr;
  std::vector<float> inputData(GetShapeSize(shapeInput), 1);
  std::vector<float> weightData(GetShapeSize(shapeWeight), 1);
  std::vector<float> biasData(GetShapeSize(shapeBias), 1);
  std::vector<float> outputData(GetShapeSize(shapeResult), 1);

  // 创建input aclTensor
  ret = CreateAclTensor(inputData, shapeInput, &deviceDataA, aclDataType::ACL_FLOAT, &input, aclFormat::ACL_FORMAT_NCL);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> inputTensorPtr(input, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataAPtr(deviceDataA, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // 创建weight aclTensor
  ret = CreateAclTensor(weightData, shapeWeight, &deviceDataB, aclDataType::ACL_FLOAT, &weight, aclFormat::ACL_FORMAT_NCL);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> weightTensorPtr(weight, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataBPtr(deviceDataB, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // 创建bias aclTensor
  ret = CreateAclTensor(biasData, shapeBias, &deviceDataC, aclDataType::ACL_FLOAT, &bias, aclFormat::ACL_FORMAT_ND);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> biasTensorPtr(bias, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataCPtr(deviceDataC, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // 创建result aclTensor
  ret = CreateAclTensor(outputData, shapeResult, &deviceDataResult, aclDataType::ACL_FLOAT, &result, aclFormat::ACL_FORMAT_NCL);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> outputTensorPtr(result, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataResultPtr(deviceDataResult, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用CANN算子库API，需要修改为具体的API名称
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 调用aclnnConvTbc第一段接口
  ret = aclnnConvTbcGetWorkspaceSize(input, weight, bias, 1, result, 1, &workspaceSize, &executor);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvTbcGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  std::unique_ptr<void, aclError (*)(void *)> workspaceAddrPtr(nullptr, aclrtFree);
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    workspaceAddrPtr.reset(workspaceAddr);
  }
  // 调用aclnnConvTbc第二段接口
  ret = aclnnConvTbc(workspaceAddr, workspaceSize, executor, stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvTbc failed. ERROR: %d\n", ret); return ret);

  // 4.（固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  auto size = GetShapeSize(shapeResult);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), deviceDataResult,
                    size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  return ACL_SUCCESS;
}

int main() {
  // 1.（固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = aclnnConvTbcTest(deviceId, stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvTbcTest failed. ERROR: %d\n", ret); return ret);

  Finalize(deviceId, stream);
  return 0;
}
```
