# aclnnSwigluHiF4Quant

## 产品支持情况

<!-- npu="960" id1 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id7 -->

## 功能说明

- 接口功能：融合Swish门控线性单元（SwiGLU）激活函数与HiFloat4量化操作，在一个kernel中完成SwiGLU激活 + HiFloat4 block-wise量化，输出量化后的fp4x2_e1m2数据及对应的hif4_scale缩放因子。

- swiglu_mode为0时的计算公式：

  $$
  swigluOut_i = Swish(A_i) \times B_i
  $$

  $$
  y, hif4Scale = HiF4Quant(swigluOut_i)
  $$

  其中，$A_i$表示$x_i$的前半部分（或后半部分，由activateLeft决定），$B_i$表示$x_i$的另一半部分。

- swiglu_mode为1时的计算公式：

  $$
  x\_glu = x\_glu.clamp(max=clampLimit)
  $$

  $$
  x\_linear = x\_linear.clamp(min=-clampLimit, max=clampLimit)
  $$

  $$
  out\_glu = x\_glu \times sigmoid(gluAlpha \times x\_glu)
  $$

  $$
  swigluOut_i = out\_glu \times (x\_linear + gluBias)
  $$

  $$
  y, hif4Scale = HiF4Quant(swigluOut_i)
  $$

  其中，$x\_glu$表示$x_i$的偶数索引部分，$x\_linear$表示$x_i$的奇数索引部分。

- HiFloat4量化逻辑（block-wise，block size = 64）：

  - 将SwiGLU输出按每64个元素（记为$V_{64}$）分块，对每个block独立计算量化参数。

  **Step 1：逐级求最大值**

  $$
  V_{max16}[k] = \max_{j=0}^{3} |V_{64}[4k+j]|, \quad k = 0,1,\ldots,15 \quad \text{(每相邻4个元素取绝对值最大，共16个值)}
  $$

  $$
  V_{max8}[m] = \max(V_{max16}[2m],\; V_{max16}[2m+1]), \quad m = 0,1,\ldots,7 \quad \text{(每相邻2个取最大，共8个值)}
  $$

  $$
  V_{max} = \max_{m=0}^{7} V_{max8}[m] \quad \text{(整个block的最大绝对值)}
  $$

  **Step 2：Level-1缩放因子（E6M2格式）**

  $$
  SF = V_{max} \times \frac{1}{7} \quad \text{(BF16常数乘法)}
  $$

  $$
  e8 = \text{Cast}_{fp8\_e6m2}(SF) \quad \text{(BF16→E6M2格式转换)}
  $$

  $$
  SF_{rec} = \frac{1}{SF} \quad \text{(BF16倒数)}
  $$

  说明：HiF4由scale = Ea（1个E6M2）+ Eb（8个E1）+ Ec（16个E1）以及data（64个S1P2）组成，Ea的DtypeMax = 2^(Eb+Ec) × DtypeMax(S1P2) = 2² × 1.75 = 7，故SF = Vmax × 1/7，该计算与scaleAlg无关、两种模式下一致。

  **Step 3：Level-2缩放因子（8个E1，每8个元素共享1个）**

  $$
  E1\_8[m] = \begin{cases} 1, & V_{max8}[m] \times SF_{rec} \geq T_8 \\ 0, & \text{otherwise} \end{cases}, \quad m = 0,1,\ldots,7
  $$

  **Step 4：Level-3缩放因子（16个E1，每4个元素共享1个）**

  $$
  E1\_16[k] = \begin{cases} 1, & V_{max16}[k] \times SF_{rec} \times 2^{-E1\_8[\lfloor k/2 \rfloor]} \geq T_{16} \\ 0, & \text{otherwise} \end{cases}, \quad k = 0,1,\ldots,15
  $$

  其中阈值由属性scaleAlg决定：

  | scaleAlg | T_8 | T_16 | 语义 |
  | :------- | :-- | :--- | :--- |
  | 0（mse_first，未指定时取此值） | 4 | 2 | 有偏实现：归一化值落在 [3.5, 4)的数截断为3.5、[1.75, 2)的数截断为1.75，存在系统性向下截断偏差，但网格利用率高、MSE更优，建议PTQ推理场景 |
  | 1（unbiased） | 3.75 | 1.875 | 无偏实现：3.75=(3.5+4)/2、1.875=(1.75+2)/2为RNE中点，[3.5, 3.75)→3.5、[3.75, 4)→4、[1.75, 1.875)→1.75、[1.875, 2)→2，消除饱和截断偏差、实现理论无偏量化，建议训练场景 |

  注：Eb+Ec+S1P2可精确表示的格点为 ±[0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 7]。两种模式下SF计算、scale打包格式与反量化（y × e8 × 2^(E1_8+E1_16)）完全一致。

  **Step 5：量化输出（E1M2格式，溢出饱和）**

  $$
  V_{in} = V_{64} \times SF_{rec} \times 2^{-E1\_8} \times 2^{-E1\_16} \quad \text{(逐元素缩放)}
  $$

  $$
  y = \text{SatCast}_{fp4x2\_e1m2}(V_{in}) \quad \text{(BF16→E1M2格式转换，溢出饱和)}
  $$

  **输出scale组装**：每个block的scale为hif4_scale类型，由e8（E6M2）、E1\_8（8-bit）、E1\_16（16-bit）组合编码而成，共4字节 = 32-bit。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnSwigluHiF4QuantGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnSwigluHiF4Quant"接口执行计算。

```Cpp
aclnnStatus aclnnSwigluHiF4QuantGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *groupIndexOptional,
  int64_t          activateDim,
  bool             activateLeft,
  int64_t          swigluMode,
  float            clampLimit,
  float            gluAlpha,
  float            gluBias,
  int64_t          axis,
  int64_t          scaleAlg,
  const aclTensor *yOut,
  const aclTensor *scaleOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnSwigluHiF4Quant(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnSwigluHiF4QuantGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1480px"><colgroup>
  <col style="width: 301px">
  <col style="width: 115px">
  <col style="width: 150px">
  <col style="width: 350px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 138px">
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
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>输入待处理的数据，公式中的x。不支持空Tensor。</td>
      <td><ul><li>shape为[X1,X2,...Xn,2H]，shape不超过7维，不小于2维。</li><li>x的最后一维必须能被128整除。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2-7</td>
      <td>√</td>
    </tr>
      <tr>
      <td>groupIndexOptional（aclTensor*）</td>
      <td>输入</td>
      <td>MoE分组需要的group_index。不传时为全行模式；传入时须为非空Tensor。</td>
      <td><ul><li>shape支持1维的Tensor，shape为[groupNum]，groupNum大于等于1且小于等于512。</li><li>可选参数，支持传空指针。</li><li>支持INT32和INT64两种数据类型。</li></ul></td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
      <tr>
      <td>activateDim（int64_t）</td>
      <td>输入</td>
      <td>表示进行Swish激活计算时，选择的指定切分轴。</td>
      <td>当前仅支持沿x的最后一轴切分，可传-1或x的维数减1。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>activateLeft（bool）</td>
      <td>输入</td>
      <td>表示是否对输入的左半部分做SwiGLU激活。</td>
      <td><ul><li>当值为false时，对输入的右半部分做激活。swiglu_mode为1时，通常对x的偶数块做激活。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>swigluMode（int64_t）</td>
      <td>输入</td>
      <td>表示SwiGLU的计算模式。</td>
      <td><ul><li>取值范围为：[0, 1]。</li><li>0：表示传统SwiGLU计算方式，将输入沿activateDim切分为两半，对前半部分做Swish激活后与后半部分相乘。</li><li>1：表示SwiGLU的变种，使用奇偶分块方式，并支持clampLimit、gluAlpha、gluBias参数。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>clampLimit（float）</td>
      <td>输入</td>
      <td>表示变体SwiGLU使用的门限值。</td>
      <td><ul><li>用于对输入进行裁剪，其值需大于0，避免过大数值影响SwiGLU计算稳定性。</li><li>建议值为7.0。</li><li>仅swigluMode=1时生效。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>gluAlpha（float）</td>
      <td>输入</td>
      <td>表示变体SwiGLU使用的缩放参数。</td>
      <td><ul><li>用于调整GLU激活函数中sigmoid部分的缩放，取值范围为任意正浮点数。</li><li>建议值为1.702。</li><li>仅swigluMode=1时生效。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>gluBias（float）</td>
      <td>输入</td>
      <td>表示变体SwiGLU使用的偏差参数。</td>
      <td><ul><li>用于在SwiGLU的线性计算中增加偏移，取值范围为任意浮点数。</li><li>建议值为1.0。</li><li>仅swigluMode=1时生效。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>axis（int64_t）</td>
      <td>输入</td>
      <td>表示HiFloat4量化发生的轴。</td>
      <td>当前仅支持沿x的最后一轴进行量化，可传-1或x的维数减1。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>scaleAlg（int64_t）</td>
      <td>输入</td>
      <td>表示HiFloat4量化的scale算法。</td>
      <td><ul><li>0：mse_first模式（未指定时取此值），有偏实现，Level-2/3判定阈值为4和2，网格利用率高、MSE更优，建议PTQ推理场景。</li><li>1：unbiased模式，无偏实现，Level-2/3判定阈值为3.75和1.875（RNE中点），消除[3.5,4)/[1.75,2)区间的饱和截断偏差，建议训练场景。</li><li>仅支持0或1，其他值报错。</li><li>两种模式下SF计算、scale输出格式与反量化计算完全一致。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>yOut（aclTensor*）</td>
      <td>输出</td>
      <td>表示输入x量化后的HiFloat4结果，对应公式中的y。不支持空Tensor。</td>
      <td><ul><li>shape为[X1,X2,...Xn,H]，尾轴为x最后一维的一半（因SwiGLU已将2H降为H）。</li><li>数据以fp4x2_e1m2格式存储，每字节包含2个fp4元素。</li></ul></td>
      <td>HIFLOAT4</td>
      <td>ND</td>
      <td>2-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scaleOut（aclTensor*）</td>
      <td>输出</td>
      <td>表示每个量化block对应的hif4_scale缩放因子，对应公式中的hif4Scale。不支持空Tensor。</td>
      <td><ul><li>shape为[X1,...,Xn, ceil(H/64), 1]，即yOut最后一维除以block size 64后向上取整，再追加一个大小为1的维度。</li><li>每个block（64个元素）对应1个hif4_scale缩放因子。</li></ul></td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
      <td>3-8</td>
      <td>√</td>
    </tr>
       <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回算子执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口会检查入参并执行tiling。tiling校验失败时返回ACLNN_ERR_INNER_TILING_ERROR（561002）。

  <table style="undefined;table-layout: fixed;width: 979px"><colgroup>
  <col style="width: 272px">
  <col style="width: 103px">
  <col style="width: 604px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的x、yOut或scaleOut是空指针。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>输入x的数据类型不在支持的范围内（仅支持FLOAT16、BFLOAT16）。</td>
    </tr>
    <tr>
      <td>输出yOut的数据类型不是HIFLOAT4。</td>
    </tr>
    <tr>
      <td>输出scaleOut的数据类型不是HIFLOAT4_SCALE。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>
        <ul>
          <li>x的维数超出[2, 7]，或x的最后一维不能被128整除。</li>
          <li>yOut的最后一维不等于x最后一维的一半，或scaleOut的shape不符合参数说明。</li>
          <li>activateDim或axis未指向x的最后一轴。</li>
          <li>swigluMode的取值超出0和1。</li>
          <li>swiglu_mode为1时，clampLimit未满足大于0的要求。</li>
        </ul>
      </td>
    </tr>
  </tbody></table>

## aclnnSwigluHiF4Quant

- **参数说明：**
  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnSwigluHiF4QuantGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>算子执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：
  - aclnnSwigluHiF4Quant默认确定性实现。

- Batch一致性：
  - aclnnSwigluHiF4Quant默认Batch一致性实现。

- 输入x对应activateDim的维度需要是2的倍数，且x的维数必须大于1维。
- 输入x的最后一维必须能被128整除。
- 输出yOut的最后一维等于输入x最后一维的一半。
- 输出scaleOut的-2维等于ceil(yOut最后一维 / 64)，-1维度固定为[1]。
- HiFloat4量化block size固定为64，不可修改。
- scaleAlg仅支持0（mse_first，未指定时取此值）或1（unbiased），其他取值报错。
- groupIndexOptional所有元素之和不能大于输入x除尾轴之外的剩余轴的乘积，groupIndexOptional的每个元素需要大于0。
- 输出yOut和scaleOut超出groupIndexOptional所有元素之和的部分未进行清理，该部分内存为垃圾数据。
- 当前仅实现activateDim和axis同时指向x的最后一轴的组合。对于n维输入，两个参数均可传-1或n-1。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```C++
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_swiglu_hi_f4_quant.h"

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

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, size_t bytes,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
  auto ret = aclrtMalloc(deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  ret = aclrtMemcpy(*deviceAddr, bytes, hostData.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. device/stream初始化
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出
  // x: shape [1, 128], bf16类型，最后一维128是64的两倍（满足SwiGLU切分要求）且能被128整除
  // yOut: shape [1, 64], HIFLOAT4类型
  // scaleOut: shape [1, 1, 1], HIFLOAT4_SCALE类型（ceil(64/64)=1，带尾部dim=1）
  std::vector<int64_t> xShape = {1, 128};
  std::vector<int64_t> yOutShape = {1, 64};
  std::vector<int64_t> scaleOutShape = {1, 1, 1};

  void* xDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  void* scaleOutDeviceAddr = nullptr;

  aclTensor* x = nullptr;
  aclTensor* out = nullptr;
  aclTensor* scaleOut = nullptr;

  // 填充x数据（128个bf16值，简单递增）
  std::vector<uint16_t> xHostData(128, 0);
  for (int i = 0; i < 128; i++) {
    // bf16: 设置简单的浮点值（1.0的bf16表示为0x3f80，2.0为0x4000）
    // 这里用简单的整数值映射到bf16的指数部分做示意
    xHostData[i] = static_cast<uint16_t>(0x3f00 + i % 16);
  }
  // yOut数据（HIFLOAT4类型，每字节包含2个fp4元素，shape[1,64]共32字节）
  std::vector<uint8_t> outHostData(32, 0);
  // scaleOut数据（将HIFLOAT4_SCALE用FLOAT类型承载，shape[1,1,1]共4字节）
  std::vector<float> scaleOutHostData(1, 0.0f);

  int64_t activateDim = -1;
  bool activateLeft = true;
  int64_t swigluMode = 0;
  float clampLimit = 7.0f;
  float gluAlpha = 1.702f;
  float gluBias = 1.0f;
  int64_t axis = -1;
  int64_t scaleAlg = 0;

  // 创建x aclTensor (BF16)
  int64_t xElementNum = GetShapeSize(xShape);
  size_t xBytes = xElementNum * sizeof(uint16_t);
  ret = CreateAclTensor(xHostData, xShape, xBytes, &xDeviceAddr, aclDataType::ACL_BF16, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建out aclTensor (HIFLOAT4)
  int64_t yOutElementNum = GetShapeSize(yOutShape);
  size_t yBytes = yOutElementNum * sizeof(uint8_t) / 2;
  ret = CreateAclTensor(outHostData, yOutShape, yBytes, &outDeviceAddr, aclDataType::ACL_HIFLOAT4, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建scaleOut aclTensor (FLOAT)
  int64_t scaleOutElementNum = GetShapeSize(scaleOutShape);
  size_t scaleBytes = scaleOutElementNum * sizeof(float);
  ret = CreateAclTensor(scaleOutHostData, scaleOutShape, scaleBytes, &scaleOutDeviceAddr, aclDataType::ACL_HIFLOAT4_SCALE, &scaleOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用CANN算子库API
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 调用aclnnSwigluHiF4Quant第一段接口
  ret = aclnnSwigluHiF4QuantGetWorkspaceSize(x, nullptr, activateDim, activateLeft, swigluMode,
      clampLimit, gluAlpha, gluBias, axis, scaleAlg, out, scaleOut, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwigluHiF4QuantGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // 调用aclnnSwigluHiF4Quant第二段接口
  ret = aclnnSwigluHiF4Quant(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwigluHiF4Quant failed. ERROR: %d\n", ret); return ret);

  // 4. 同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值
  auto yHostElementNum = GetShapeSize(yOutShape) / 2;
  std::vector<uint8_t> yResultData(yHostElementNum, 0);
  ret = aclrtMemcpy(yResultData.data(), yBytes, outDeviceAddr, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y result from device to host failed. ERROR: %d\n", ret); return ret);

  auto scaleHostElementNum = GetShapeSize(scaleOutShape);
  std::vector<float> scaleResultData(scaleHostElementNum, 0.0f);
  ret = aclrtMemcpy(scaleResultData.data(), scaleHostElementNum * sizeof(float), scaleOutDeviceAddr,
      scaleHostElementNum * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy scale result from device to host failed. ERROR: %d\n", ret); return ret);

  for (int64_t i = 0; i < std::min(yHostElementNum, (int64_t)16); i++) {
    LOG_PRINT("y[%ld] is: 0x%02x (包含2个fp4的values)\n", i, yResultData[i]);
  }
  for (int64_t i = 0; i < scaleHostElementNum; i++) {
    LOG_PRINT("scale[%ld] is: %f\n", i, scaleResultData[i]);
  }

  // 6. 释放aclTensor
  aclDestroyTensor(x);
  aclDestroyTensor(out);
  aclDestroyTensor(scaleOut);
  // 7. 释放device资源
  aclrtFree(xDeviceAddr);
  aclrtFree(outDeviceAddr);
  aclrtFree(scaleOutDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
