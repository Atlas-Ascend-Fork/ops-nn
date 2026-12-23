# aclnnGemmSymm

## 产品支持情况

<!-- npu="960" id12 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id12 -->
<!-- npu="950" id10 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id10 -->
<!-- npu="A3" id1 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="310b" id3 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id5 -->

## 功能说明

- 接口功能：通过isInplace选择两种对称矩阵乘模式，共用同一套aclnn接口。
  - isInplace = false（输出对称）：计算α × (A @ B) + β × C，结果写入独立输出Y。调用方必须保证按`transposeA`和`transposeB`计算的A @ B对称；β非零时，C也必须对称。计算结果仅对满足这些前置条件的输入有保证。内核写出完整的对称矩阵，对角块只写一次，非对角块用同一次乘积写出(m, n)和(n, m)。
  - isInplace = true（默认，输入对称，对标cublas symm）：side决定对称矩阵的位置。side="left"（默认）时a为对称矩阵（仅fillMode指定的三角（含对角）有效，镜像三角可为任意数据），b为稠密矩阵，计算C_out = α × (A_sym @ B) + β × C；side="right"（暂不支持）时b为对称矩阵（仅fillMode指定的三角（含对角）有效，镜像三角可为任意数据），a为稠密矩阵，计算C_out = α × (A @ B_sym) + β × C。结果原地写回c，aclnn的输出y必须传nullptr。
<!-- npu="950" id13 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持inplace和非inplace模式。
<!-- end id13 -->
<!-- npu="960" id17 -->
- <term>Ascend 960DT系列产品</term>：仅支持inplace模式。
<!-- end id17 -->
- 计算公式：
  - isInplace = false（transposeA、transposeB均为false，a为(…, m, k)，b为(…, k, m)，2维或带一个batch轴的3维）：

    $$
    Y = \alpha \times (A @ B) + \beta \times C
    $$

    transposeA为true时，a以(…, k, m)存储；transposeB为true时，b以(…, m, k)存储。两种转置只改变读入布局，输出始终是(…, m, m)。

  - isInplace = true（2~6维，前导轴为batch；y必须为nullptr）：

    - side="left"（默认，a为对称矩阵，b为稠密矩阵）：

      $$
      C_{\mathrm{out}} = \alpha \times (A_{\mathrm{sym}} @ B) + \beta \times C
      $$

    - side="right"（暂不支持，b为对称矩阵，a为稠密矩阵）：

      $$
      C_{\mathrm{out}} = \alpha \times (A @ B_{\mathrm{sym}}) + \beta \times C
      $$

    side仅支持"left"（"right"暂不支持）；transposeB为true时b以(…, n, m)存储（按(…, m, n)解读）；fillMode为"up"/"low"，指定对称矩阵（side="left"时为a，side="right"时为b）中有效的上/下三角（含对角）。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用aclnnGemmSymmGetWorkspaceSize接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用aclnnGemmSymm接口执行计算。

```cpp
aclnnStatus aclnnGemmSymmGetWorkspaceSize(
  const aclTensor *a,
  const aclTensor *b,
  const aclTensor *c,
  aclTensor       *y,
  const aclScalar *alphaOptional,
  const aclScalar *betaOptional,
  bool            transposeA,
  bool            transposeB,
  bool            isInplace,
  const char      *fillMode,
  const char      *side,
  int8_t          cubeMathType,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnGemmSymm(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnGemmSymmGetWorkspaceSize

- **参数说明：**
  <table style="undefined;table-layout: fixed; width: 1508px"><colgroup>
  <col style="width: 151px">
  <col style="width: 121px">
  <col style="width: 301px">
  <col style="width: 331px">
  <col style="width: 237px">
  <col style="width: 111px">
  <col style="width: 111px">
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
      <td>a</td>
      <td>输入</td>
      <td>表示矩阵乘的左矩阵，公式中的A。</td>
      <td><ul><li>支持FLOAT16、BFLOAT16；仅isInplace = true时另支持FLOAT32（HF32计算，fp32累加/输出）；a、b、c、y必须是同一种。</li>
      <li>非inplace：transposeA为false时shape为(…, m, k)，为true时shape为(…, k, m)；inplace：side="left"时为对称矩阵（仅fillMode指定的三角有效），side="right"时为稠密矩阵（暂不支持），transposeA忽略。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT32（仅inplace，HF32）</td>
      <td>ND</td>
      <td>2~3（非inplace）；2~6（inplace）</td>
      <td>√</td>
    </tr>
    <tr>
      <td>b</td>
      <td>输入</td>
      <td>表示矩阵乘的右矩阵，公式中的B。</td>
      <td><ul><li>数据类型、维度数与a一致。</li>
      <li>非inplace：transposeB为false时shape为(…, k, m)，为true时shape为(…, m, k)；batch轴与a一致。</li>
      <li>inplace：side="left"时为稠密矩阵，side="right"时为对称矩阵（仅fillMode指定的三角有效，暂不支持）；transposeB为true时以转置布局存储；前导batch轴与a一致。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT32（仅inplace，HF32）</td>
      <td>ND</td>
      <td>2~3（非inplace）；2~6（inplace）</td>
      <td>√</td>
    </tr>
    <tr>
      <td>c</td>
      <td>输入/输出</td>
      <td>表示残差矩阵，公式中的C。非inplace模式下为输入；inplace模式下为in/out buffer。</td>
      <td><ul><li>非inplace：c可选；β不为0时必须传入，shape为(…, m, m)，batch轴与a一致；β为0时可以传nullptr，此时不读取C。</li>
      <li>inplace：c必传，shape为(…, m, n)，前导batch轴与a一致；结果原地写回c。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT32（仅inplace，HF32）</td>
      <td>ND</td>
      <td>2~3（非inplace）；2~6（inplace）</td>
      <td>√</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示计算结果，公式中的Y。</td>
      <td>非inplace：shape为(…, m, m)，维度数和batch轴与a一致，结果写入y、不覆盖c。inplace：必须传nullptr（结果原地写回c）。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32（仅inplace，HF32）</td>
      <td>ND</td>
      <td>2~3（非inplace）；inplace传nullptr</td>
      <td>√</td>
    </tr>
    <tr>
      <td>alphaOptional(α)</td>
      <td>输入</td>
      <td>表示公式中的α。</td>
      <td>为nullptr时默认取1.0。为0时跳过矩阵乘，输出为β × C。</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>betaOptional(β)</td>
      <td>输入</td>
      <td>表示公式中的β。</td>
      <td>为nullptr时默认取1.0，此时必须传入c。</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>transposeA</td>
      <td>输入</td>
      <td>是否按转置布局解读a。</td>
      <td>非inplace：为true时a以(…, k, m)存储；inplace：忽略。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>transposeB</td>
      <td>输入</td>
      <td>是否按转置布局解读b。</td>
      <td>非inplace：为true时b以(…, m, k)存储；inplace：为true时b以(…, n, m)存储（按(…, m, n)解读）。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>isInplace</td>
      <td>输入</td>
      <td>是否原地累加。</td>
      <td>false（输出对称，非inplace模式）或true（输入对称，原地更新C，inplace模式）。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>fillMode</td>
      <td>输入</td>
      <td>三角模式。</td>
      <td>isInplace = false时仅支持"full"；isInplace = true时支持"up"/"low"（默认"up"），指定对称矩阵（side="left"时为a，side="right"时为b）的有效三角。</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>side</td>
      <td>输入</td>
      <td>对称矩阵位置。</td>
      <td>isInplace = false时仅支持"out"；isInplace = true时"left"（默认）表示a为对称矩阵（A_sym @ B），"right"表示b为对称矩阵（A @ B_sym，暂不支持）。</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cubeMathType</td>
      <td>输入</td>
      <td>指定Cube计算后的累加精度。</td>
      <td>4表示高精度，且只在传入C且beta不为0时生效：Fixpipe把fp32累加器原样写入UB，向量加完再cast回输入类型。没有x3时与0、1、2、3相同，Fixpipe直接cast成fp16或bf16。inplace下FLOAT16/BFLOAT16忽略该值（保持输入dtype）；FLOAT32输入只支持1/3（HF32计算，fp32累加/输出），传入其他值返回参数错误。</td>
      <td>INT8</td>
      <td>-</td>
      <td>-</td>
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
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：
  <table style="undefined;table-layout: fixed; width: 809px"><colgroup>
  <col style="width: 257px">
  <col style="width: 121px">
  <col style="width: 431px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_NULLPTR</td>
      <td rowspan="2">161001</td>
      <td>a、b是空指针，或isInplace = false时y是空指针。</td>
    </tr>
    <tr>
      <td>isInplace = false且β不为0时c是空指针。</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>a、b、c、y的数据类型不是FLOAT16/BFLOAT16（isInplace = true另支持FLOAT32），彼此不一致，或数据格式不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>维度数不在[2, 6]内（isInplace = false仅支持2或3），或a、b、y以及已传入的c维度数不一致。</td>
    </tr>
    <tr>
      <td>m、k或Batch超出取值范围，或b、c、y的shape与a不匹配。</td>
    </tr>
    <tr>
      <td>isInplace = false时fillMode不是"full"，或isInplace = true时fillMode不是"up"/"low"。</td>
    </tr>
    <tr>
      <td>isInplace = false时side不是"out"，或isInplace = true时side不是"left"（"right"暂不支持），或isInplace = true时y不为nullptr，或c为nullptr。</td>
    </tr>
    <tr>
      <td>cubeMathType不在0到4之间，或isInplace = true且输入为FLOAT32时cubeMathType不是1或3。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>当前产品不支持该接口。</td>
    </tr>
  </tbody>
  </table>

## aclnnGemmSymm

- **参数说明：**

  <div style="overflow-x: auto;">
  <table style="undefined;table-layout: fixed; width: 1030px"><colgroup>
  <col style="width: 250px">
  <col style="width: 130px">
  <col style="width: 650px">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnGemmSymmGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的stream。</td>
    </tr>
  </tbody>
  </table>
  </div>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性说明：

  <!-- npu="950" id11 -->
  - <term>Ascend 950PR&950DT系列产品</term>：aclnnGemmSymm默认确定性实现。非inplace模式下每个输出元素由单条Cube乘积写出，对角块只写一次，非对角块的两处写出使用同一次乘积；inplace模式下每个输出元素由单条Mmad链按固定顺序累加，原地写回c。
  <!-- end id11 -->
  <!-- npu="960" id18 -->
  - <term>Ascend 960DT系列产品</term>：aclnnGemmSymm默认确定性实现。inplace模式下每个输出元素由单条Mmad链按固定顺序累加，原地写回c。
  <!-- end id18 -->

- 非inplace模式：m的取值范围为`[1, INT32_MAX]`，k和batch的取值范围为`[0, INT32_MAX]`（`INT32_MAX`是32位有符号整数的最大值）。k为0或α为0时不做矩阵乘，输出为β × C；此时若β也为0，输出为全0。对于三维输入，当`batch=0`且其余参数合法时，输出y为空张量，形状为`[0, m, m]`，跳过矩阵乘计算。
- inplace模式：m、n取值范围为`[0, INT32_MAX]`，所有batch维的乘积不得超过INT32_MAX。
- inplace短路路径（参考aclnnGemmSyrk）：
  - m、n或batch乘积为0时为空张量no-op，接口直接返回成功，不启动kernel；
  - α为0时跳过矩阵乘，输出为β × C（β为0时输出全0，不读取C）；
  - β为0时不读取C，C中的NaN/Inf不会传播到输出。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

### 非inplace模式调用示例

```cpp
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_gemm_symm.h"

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
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

float Bf16ToFloat(uint16_t h) {
  uint32_t bits = static_cast<uint32_t>(h) << 16;
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // Y = 1 * (A @ B)，A为 (4, 2) 全1，B为 (2, 4) 全1，beta为0，不传c。结果为全2。
  std::vector<int64_t> aShape = {4, 2};
  std::vector<int64_t> bShape = {2, 4};
  std::vector<int64_t> yShape = {4, 4};
  void* aDeviceAddr = nullptr;
  void* bDeviceAddr = nullptr;
  void* yDeviceAddr = nullptr;
  aclTensor* a = nullptr;
  aclTensor* b = nullptr;
  aclTensor* y = nullptr;
  std::vector<uint16_t> aHostData(GetShapeSize(aShape), 0x3f80); // bf16的1.0
  std::vector<uint16_t> bHostData(GetShapeSize(bShape), 0x3f80);
  std::vector<uint16_t> yHostData(GetShapeSize(yShape), 0);
  ret = CreateAclTensor(aHostData, aShape, &aDeviceAddr, aclDataType::ACL_BF16, &a);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(bHostData, bShape, &bDeviceAddr, aclDataType::ACL_BF16, &b);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_BF16, &y);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  float alphaValue = 1.0f;
  float betaValue = 0.0f;
  aclScalar* alpha = aclCreateScalar(&alphaValue, aclDataType::ACL_FLOAT);
  aclScalar* beta = aclCreateScalar(&betaValue, aclDataType::ACL_FLOAT);
  CHECK_RET(alpha != nullptr && beta != nullptr, return ACL_ERROR_INTERNAL_ERROR);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnGemmSymmGetWorkspaceSize(a, b, nullptr, y, alpha, beta, false, false, false, "full", "out", 0,
                                      &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGemmSymmGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  ret = aclnnGemmSymm(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGemmSymm failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  auto size = GetShapeSize(yShape);
  std::vector<uint16_t> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), yDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    float diff = std::fabs(Bf16ToFloat(resultData[i]) - 2.0f);
    CHECK_RET(diff < 1e-2f, LOG_PRINT("result[%ld] is: %f, expected 2.0\n", i, Bf16ToFloat(resultData[i]));
              return ACL_ERROR_FAILURE);
  }
  LOG_PRINT("aclnnGemmSymm result check: PASS\n");

  aclDestroyTensor(a);
  aclDestroyTensor(b);
  aclDestroyTensor(y);
  aclDestroyScalar(alpha);
  aclDestroyScalar(beta);
  aclrtFree(aDeviceAddr);
  aclrtFree(bDeviceAddr);
  aclrtFree(yDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```

### inplace模式调用示例

`isInplace = true`时仅fillMode指定的三角有效，b、c为稠密(…, m, n)，输出原地写回c（aclnn的输出y必须传nullptr）。
下面示例复用上文`Init / CreateAclTensor / GetShapeSize`等辅助函数，仅展示与非inplace模式不同的构造与调用
（A仅上三角有效，B为(4, 3)，C为(4, 3)且原地更新；y传nullptr；α=β=1）：

```cpp
int RunInplaceExample() {
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // A(4,4) 对称，仅fillMode="up" 上三角有效；B(4,3)；C为 (4,3) in/out buffer，y传nullptr。
  std::vector<int64_t> aShape = {4, 4};
  std::vector<int64_t> bShape = {4, 3};
  std::vector<int64_t> cnShape = {4, 3};
  void* aDeviceAddr = nullptr;
  void* bDeviceAddr = nullptr;
  void* cDeviceAddr = nullptr; // C为in/out buffer（原地更新）
  aclTensor* a = nullptr;
  aclTensor* b = nullptr;
  aclTensor* c = nullptr;
  std::vector<uint16_t> aHostData(GetShapeSize(aShape), 0x3f80); // bf16 1.0
  std::vector<uint16_t> bHostData(GetShapeSize(bShape), 0x3f80);
  std::vector<uint16_t> cHostData(GetShapeSize(cnShape), 0);    // beta项初始为0
  ret = CreateAclTensor(aHostData, aShape, &aDeviceAddr, aclDataType::ACL_BF16, &a);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(bHostData, bShape, &bDeviceAddr, aclDataType::ACL_BF16, &b);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cHostData, cnShape, &cDeviceAddr, aclDataType::ACL_BF16, &c);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  float alphaValue = 1.0f;
  float betaValue = 1.0f;
  aclScalar* alpha = aclCreateScalar(&alphaValue, aclDataType::ACL_FLOAT);
  aclScalar* beta = aclCreateScalar(&betaValue, aclDataType::ACL_FLOAT);
  CHECK_RET(alpha != nullptr && beta != nullptr, return ACL_ERROR_INTERNAL_ERROR);

  // inplace专用参数：isInplace=true、fillMode="up"、side="left"、transpose不拦截；y传nullptr（结果原地写回c）。
  // 16位取cubeMathType=0（保持dtype）；若a/b/c为FLOAT32，则cubeMathType必须取1或3（HF32）。
  int8_t cubeMathType = 0;
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnGemmSymmGetWorkspaceSize(a, b, c, nullptr, alpha, beta, /*transposeA=*/false, /*transposeB=*/false,
                                      /*isInplace=*/true, /*fillMode=*/"up", /*side=*/"left", cubeMathType,
                                      &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed: %d\n", ret); return ret);
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
  }
  ret = aclnnGemmSymm(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGemmSymm failed: %d\n", ret); return ret);
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 结果原地写回C（此处省略结果比对，参考full示例的device->host拷贝逻辑）。
  aclDestroyTensor(a);
  aclDestroyTensor(b);
  aclDestroyTensor(c);
  aclDestroyScalar(alpha);
  aclDestroyScalar(beta);
  aclrtFree(aDeviceAddr);
  aclrtFree(bDeviceAddr);
  aclrtFree(cDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```

> **inplace说明**：inplace模式输出原地写回c，aclnn的输出y必须传nullptr（不再要求c与y同址）。
> aclnn级调用示例见`examples/arch35/test_aclnn_gemm_symm_inplace.cpp`（y传nullptr、结果写回c）；数值正确性由kernel模式ST覆盖。
