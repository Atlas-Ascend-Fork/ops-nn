# aclnnCrossEntropyLoss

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

- 接口功能：计算输入的交叉熵损失。
- 计算公式：

  reductionOptional = mean时，交叉熵损失loss的计算公式为：

  $$
  l_n = -weight_{y_n}*log\frac{exp(x_{n,y_n})}{\sum_{c=1}^Cexp(x_{n,c})}*1\{y_n\ !=\ ignoreIndex \}
  $$

  $$
  loss=\begin{cases}\sum_{n=1}^N\frac{1}{\sum_{n=1}^Nweight_{y_n}*1\{y_n\ !=\ ignoreIndex \}}l_n,&\text{if reductionOptional = 'mean'} \\\sum_{n=1}^Nl_n,&\text {if reductionOptional = 'sum'}\\\{l_0,l_1,...,l_n\},&\text{if reductionOptional = 'none'}\end{cases}
  $$

  log\_prob计算公式为：

  $$
  lse_n = log\sum_{c=1}^{C}exp(x_{n,c})
  $$

  $$
  logProb_{n,c} = x_{n,c} - lse_n
  $$

  labelSmoothing不为0时，损失在上述结果与均匀分布平滑项之间插值，记平滑项为：

  $$
  smooth_n = -\sum_{c=1}^{C}weight_c*logProb_{n,c}*1\{y_n\ !=\ ignoreIndex \}
  $$

  则各归约方式下的损失为：

  $$
  loss=\begin{cases}(1-labelSmoothing)*mean_n+\frac{labelSmoothing}{C}*\frac{\sum_{n=1}^Nsmooth_n}{\sum_{n=1}^Nweight_{y_n}*1\{y_n\ !=\ ignoreIndex \}},&\text{if reductionOptional = 'mean'} \\(1-labelSmoothing)*\sum_{n=1}^Nl_n+\frac{labelSmoothing}{C}*\sum_{n=1}^Nsmooth_n,&\text{if reductionOptional = 'sum'}\\(1-labelSmoothing)*l_n+\frac{labelSmoothing}{C}*smooth_n,&\text{if reductionOptional = 'none'}\end{cases}
  $$

  zloss计算公式为（当前版本未实现，仅作接口语义说明）：

  $$
  zloss_n = lseSquareScaleForZloss * (lse_n)^2
  $$

  其中，N为批处理大小，C为标签数。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnCrossEntropyLossGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnCrossEntropyLoss”接口执行计算。

```cpp
aclnnStatus aclnnCrossEntropyLossGetWorkspaceSize(
    const aclTensor *input,
    const aclTensor *target,
    const aclTensor *weightOptional,
    char            *reductionOptional,
    int64_t          ignoreIndex,
    double           labelSmoothing,
    double           lseSquareScaleForZloss,
    bool             returnZloss,
    const aclTensor *lossOut,
    const aclTensor *logProbOut,
    const aclTensor *zlossOut,
    const aclTensor *lseForZlossOut,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnCrossEntropyLoss(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnCrossEntropyLossGetWorkspaceSize

- **参数说明**
    <table style="undefined;table-layout: fixed; width: 1370px"><colgroup>
    <col style="width: 208px">
    <col style="width: 120px">
    <col style="width: 256px">
    <col style="width: 226px">
    <col style="width: 149px">
    <col style="width: 111px">
    <col style="width: 155px">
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
    <td>input（aclTensor*）</td>
    <td>输入</td>
    <td>公式中的x。</td>
    <td>空Tensor（N为0或C为0）的接受范围与输出行为见“约束说明”的空Tensor与零长维声明。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
    <td>(N,C)<br>N为批处理大小，C为标签数，必须大于0</td>
    <td>√</td>
    </tr>
    <tr>
    <td>target（aclTensor*）</td>
    <td>输入</td>
    <td>表示标签，公式中的y。</td>
    <td>-</td>
    <td>INT32<span><sup>2</sup></span>、INT64</td>
    <td>ND</td>
    <td>(N)<br>N与input第零维相等。数值范围为[0, C)，当指定了ignoreIndex时，target的值也可以等于ignoreIndex。</td>
    <td>√</td>
    </tr>
    <tr>
    <td>weightOptional（aclTensor*）</td>
    <td>输入</td>
    <td>表示为每个类别指定的缩放权重，公式中的weight。</td>
    <td>如果不给定，则不对target加权。</td>
    <td>FLOAT</td>
    <td>ND</td>
    <td>(C)</td>
    <td>√</td>
    </tr>
    <tr>
    <td>reductionOptional（char*）</td>
    <td>输入</td>
    <td>表示loss的归约方式。</td>
    <td>支持["mean", "sum", "none"]。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>ignoreIndex（int64_t）</td>
    <td>输入</td>
    <td>指定被忽略的标签值。target取值为[0,C)的非负类标签，因此ignoreIndex为负数（含算子默认值-100）时不会与任何target相等，即不忽略任何样本；为非负数时，忽略target中等于该值的样本。</td>
    <td>-</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>labelSmoothing（double）</td>
    <td>输入</td>
    <td>表示计算loss时的平滑量。</td>
    <td>数值在[0.0, 1.0]之间。</td>
    <td>DOUBLE</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>lseSquareScaleForZloss（double）</td>
    <td>输入</td>
    <td>表示zloss计算所需的scale。公式中的lse_square_scale_for_zloss。默认值为0.0。</td>
    <td>zloss功能当前版本未实现，该参数不生效且不做取值校验，传入任意值均不影响计算结果。</td>
    <td>DOUBLE</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>returnZloss（bool）</td>
    <td>输入</td>
    <td>控制是否返回zloss输出。默认值为false。</td>
    <td>zloss功能当前版本未实现，该参数不生效：传入true或false均不产出zloss。</td>
    <td>BOOL</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>lossOut（aclTensor*）</td>
    <td>输出</td>
    <td>表示输出损失。</td>
    <td>reductionOptional为“none”时，shape为[N]，与input第零维一致；否则shape为[1]。</td>
    <td>与input相同</td>
    <td>ND</td>
    <td>-</td>
    <td>×</td>
    </tr>
    <tr>
    <td>logProbOut（aclTensor*）</td>
    <td>输出</td>
    <td>表示输出给反向计算的logProb。</td>
    <td>-</td>
    <td>与input相同</td>
    <td>ND</td>
    <td>(N,C)</td>
    <td>×</td>
    </tr>
    <tr>
    <td>zlossOut（aclTensor*）</td>
    <td>输出</td>
    <td>表示辅助损失。</td>
    <td>zloss功能当前版本未实现，该输出为形状占位的保留输出：Shape推导固定为[1]，算子不写入其内容，其值未定义，不得作为计算结果使用。</td>
    <td>与input相同</td>
    <td>ND</td>
    <td>[1]</td>
    <td>×</td>
    </tr>
    <tr>
    <td>lseForZlossOut（aclTensor*）</td>
    <td>输出</td>
    <td>表示zloss场景输出给反向的Tensor。</td>
    <td>zloss功能当前版本未实现，该输出为形状占位的保留输出：Shape推导固定为[1]，算子不写入其内容，其值未定义，不得作为计算结果使用。</td>
    <td>与input相同</td>
    <td>ND</td>
    <td>[1]</td>
    <td>×</td>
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
    <td>返回op执行器，包含了算子计算流程。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    </tbody>
    </table>

  <!-- npu="A3,910b" id7 -->
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：
    - 上表数据类型列中的角标 <span title="Atlas A3/A2 不支持"><sup>2</sup></span> 代表该系列不支持的数据类型
    - target不支持INT32
  <!-- end id7 -->

- **返回值**

  返回aclnnStatus状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：
    <table style="undefined;table-layout: fixed; width: 1244px"><colgroup>
    <col style="width: 319px">
    <col style="width: 125px">
    <col style="width: 800px">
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
        <td>传入的input、target、lossOut、logProbOut、zlossOut、lseForZlossOut是空指针。</td>
      </tr>
      <tr>
        <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="3">161002</td>
        <td>传入的input、lossOut、logProbOut、zlossOut、lseForZlossOut的数据类型不在{FLOAT16, FLOAT32, BFLOAT16}内。</td>
      </tr>
      <tr>
        <td>传入的target的数据类型不在{INT32, INT64}内。</td>
      </tr>
      <tr>
        <td>传入的weightOptional的数据类型不是FLOAT。</td>
      </tr>
      <tr>
        <td rowspan="9">ACLNN_ERR_INNER_TILING_ERROR</td>
        <td rowspan="9">561002</td>
        <td>传入的input的维度不等于2，或target的维度不等于1。</td>
      </tr>
      <tr>
        <td>传入的target第零维与input第零维不相等。</td>
      </tr>
      <tr>
        <td>传入的weightOptional第零维与input第一维不相等。</td>
      </tr>
      <tr>
        <td>传入的input的N不为0且C为0。</td>
      </tr>
      <tr>
        <td>传入的lossOut的shape与reductionOptional不自洽（reductionOptional为"none"时应与input第零维一致，否则应为[1]）。</td>
      </tr>
      <tr>
      <td>reductionOptional不为"none"时，传入的zlossOut的元素个数不为1（元素个数为0表示不需要该输出，跳过校验）。</td>
      </tr>
      <tr>
        <td>target为INT32类型时，传入的ignoreIndex大于2147483647。</td>
      </tr>
      <tr>
        <td>传入的reductionOptional不在{"none", "mean", "sum"}内。</td>
      </tr>
      <tr>
        <td>传入的labelSmoothing不在[0.0, 1.0]内。</td>
      </tr>
    </tbody>
    </table>

  说明：lseSquareScaleForZloss与returnZloss对应的zloss功能当前版本未实现，这两个参数不参与校验，传入任意值均不会报错（取值也不影响计算结果）。zlossOut与lseForZlossOut为形状占位的保留输出，Shape推导固定为[1]。

## aclnnCrossEntropyLoss

- **参数说明**
    <table style="undefined;table-layout: fixed; width: 1244px"><colgroup>
      <col style="width: 200px">
      <col style="width: 162px">
      <col style="width: 882px">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnCrossEntropyLossGetWorkspaceSize获取。</td>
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

  aclnnStatus: 返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

  - target仅支持类标签索引，不支持概率输入。
  - input必须为rank-2的(N,C)，target必须为rank-1的(N)且与input第零维相等；传入weightOptional时必须为rank-1的(C)。不支持广播。
  - weightOptional的数据类型固定为FLOAT，不随input的数据类型变化。
  - 所有输入与输出的数据格式均为ND。
  - 四个输出的数据类型与input相同。lossOut的shape由reductionOptional决定："none"为[N]，"mean"/"sum"为[1]；logProbOut恒为(N,C)；zlossOut与lseForZlossOut为形状占位的保留输出，Shape推导固定为[1]。
  - zloss相关功能当前版本未实现：lseSquareScaleForZloss与returnZloss不生效（且不做取值校验）；zlossOut与lseForZlossOut必须按[1]形状传入，接口不写入其内容，其值未定义，不得作为计算结果使用。
  - 空Tensor与零长维：动态Shape声明下，Shape推导不拒绝N为0或C为0的输入；N为0时，lossOut在reductionOptional为"none"时为空Tensor（shape为[0]），logProbOut为空Tensor（shape为(0,C)）。上述边界输入均未在仓内用例覆盖。

  <!-- npu="950,960" id10 -->
  - <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：N为0（C大于0或C为0）时，第一段接口aclnnCrossEntropyLossGetWorkspaceSize返回ACLNN_SUCCESS，算子不进行实际计算，reductionOptional为"mean"时lossOut[0]为NaN，为"sum"时lossOut[0]为0；N不为0且C为0时，第一段接口返回ACLNN_ERR_INNER_TILING_ERROR（错误码561002）。
  <!-- end id10 -->
  <!-- npu="A3,910b" id11 -->
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：N为0或C为0时，除上述输出shape外，第一段接口的返回值与执行阶段的行为未在仓内用例覆盖，调用方不应依赖其具体取值。
  <!-- end id11 -->
  - 动态Shape与动态Rank：算子声明支持动态Shape与动态Rank（DynamicShapeSupportFlag与DynamicRankSupportFlag均为true）。输入为未知Rank（-2）时，lossOut与logProbOut同样推导为未知Rank；具体化后仍必须满足上述rank-2/rank-1约束，否则在Shape推导阶段返回校验失败。动态Shape下reductionOptional决定lossOut的形状：none为[N]，mean/sum为[1]。

  <!-- npu="950,960" id8 -->
  - <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：当target为INT32类型时，ignoreIndex取值不能大于2147483647，超出时返回参数校验失败。
  <!-- end id8 -->

  - 确定性计算：
    - aclnnCrossEntropyLoss默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_cross_entropy_loss.h"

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
  int64_t shape_size = 1;
  for (auto i : shape) {
    shape_size *= i;
  }
  return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // 固定写法，初始化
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
                    aclDataType dataType, aclTensor** tensor) {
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
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
    // 1.（固定写法）device/stream初始化,参考acl API对外接口列表
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // check根据自己的需要处理
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> inputShape = {2, 5};
    std::vector<int64_t> targetShape = {2,};
    std::vector<int64_t> weightShape = {5,};
    std::vector<int64_t> lossOutShape = {1,};
    std::vector<int64_t> logProbOutShape = {2,5};
    std::vector<int64_t> zlossOutShape = {1,};
    std::vector<int64_t> lseForZlossOutShape = {1,};

    void* inputDeviceAddr = nullptr;
    void* targetDeviceAddr = nullptr;
    void* weightDeviceAddr = nullptr;

    void* lossOutDeviceAddr = nullptr;
    void* logProbOutDeviceAddr = nullptr;
    void* zlossDeviceAddr = nullptr;
    void* lseForZlossDeviceAddr = nullptr;
    aclTensor* input = nullptr;
    aclTensor* target = nullptr;
    aclTensor* weight = nullptr;
    aclTensor* lossOut = nullptr;
    aclTensor* logProbOut = nullptr;
    aclTensor* zloss = nullptr;
    aclTensor* lseForZloss = nullptr;

    // data
    std::vector<float> inputHostData = {5, 0, 3, 3, 7,
                                            9, 3, 5, 2, 4};
    std::vector<int64_t> targetHostData = {0, 0};
    std::vector<float> weightHostData = {1.0, 2.0, 3.0, 3.0, 7.0};
    std::vector<float> lossOutHostData = {1.0937543};
    std::vector<float> logProbOutHostData = {
        -2.159461, -7.159461, -4.159461, -4.159461, -0.159461,
        -0.0280476, -6.0280476, -4.0280476, -7.0280476, -5.0280476};
    std::vector<float> zlossOutHostData = {0};
    std::vector<float> lseForZlossOutHostData = {0};

    // attr
    char* reduction = "mean";
    int64_t ignoreIndex = -100;
    double labelSmoothing = 0.0;
    double lseSquareScaleForZloss = 0.0;
    bool returnZloss = 0;

    // 创建input aclTensor
    ret = CreateAclTensor(inputHostData, inputShape, &inputDeviceAddr, aclDataType::ACL_FLOAT, &input);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建target aclTensor
    ret = CreateAclTensor(targetHostData, targetShape, &targetDeviceAddr, aclDataType::ACL_INT64, &target);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建weight aclTensor
    ret = CreateAclTensor(weightHostData, weightShape, &weightDeviceAddr, aclDataType::ACL_FLOAT, &weight);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建lossOut aclTensor
    ret = CreateAclTensor(lossOutHostData, lossOutShape, &lossOutDeviceAddr, aclDataType::ACL_FLOAT, &lossOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建logProbOut aclTensor
    ret = CreateAclTensor(logProbOutHostData, logProbOutShape, &logProbOutDeviceAddr, aclDataType::ACL_FLOAT, &logProbOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建zloss aclTensor
    ret = CreateAclTensor(zlossOutHostData, zlossOutShape, &zlossDeviceAddr, aclDataType::ACL_FLOAT, &zloss);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建lseForZloss aclTensor
    ret = CreateAclTensor(lseForZlossOutHostData, lseForZlossOutShape, &lseForZlossDeviceAddr, aclDataType::ACL_FLOAT, &lseForZloss);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // 3. 调用CANN算子库API，需要修改为具体的API名称
    // 调用aclnnCrossEntropyLoss第一段接口
    ret = aclnnCrossEntropyLossGetWorkspaceSize(input, target, weight, reduction, ignoreIndex, labelSmoothing, lseSquareScaleForZloss, returnZloss, lossOut, logProbOut, zloss, lseForZloss, &workspaceSize, &executor);

    CHECK_RET(
        ret == ACL_SUCCESS,
        LOG_PRINT("aclnnCrossEntropyLossGetWorkspaceSize failed. ERROR: %d\n",
                    ret);
        return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void *workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
                return ret);
    }

    // 调用aclnnCrossEntropyLoss第二段接口
    ret = aclnnCrossEntropyLoss(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
                LOG_PRINT("aclnnCrossEntropyLoss failed. ERROR: %d\n", ret);
                return ret);

    // 4.（固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
                LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
                return ret);

    // 5.获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改

    auto size1 = GetShapeSize(lossOutShape);
    auto size2 = GetShapeSize(logProbOutShape);
    std::vector<float> resultData1(size1, 0);
    std::vector<float> resultData2(size2, 0);
    ret = aclrtMemcpy(resultData1.data(), resultData1.size() * sizeof(resultData1[0]), lossOutDeviceAddr,
                        size1 * sizeof(resultData1[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy loss result from device to host failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("loss is: \n[");
    for (int64_t i = 0; i < size1; i++) {
        LOG_PRINT("%f, ", resultData1[i]);
    }
    LOG_PRINT("]\n");

    ret = aclrtMemcpy(resultData2.data(), resultData2.size() * sizeof(resultData2[0]), logProbOutDeviceAddr,
                        size2 * sizeof(resultData2[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy logProb result from device to host failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("logprob is: \n [");
    for (int64_t i = 0; i < size2; i++) {
        LOG_PRINT("%f,", resultData2[i]);
    }
    LOG_PRINT("]\n");

    // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
    aclDestroyTensor(input);
    aclDestroyTensor(target);
    aclDestroyTensor(weight);
    aclDestroyTensor(lossOut);
    aclDestroyTensor(logProbOut);
    aclDestroyTensor(zloss);
    aclDestroyTensor(lseForZloss);

    // 7. 释放device资源
    aclrtFree(inputDeviceAddr);
    aclrtFree(targetDeviceAddr);
    aclrtFree(weightDeviceAddr);
    aclrtFree(lossOutDeviceAddr);
    aclrtFree(logProbOutDeviceAddr);
    aclrtFree(zlossDeviceAddr);
    aclrtFree(lseForZlossDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
