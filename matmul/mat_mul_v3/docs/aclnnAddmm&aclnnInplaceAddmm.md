# aclnnAddmm&aclnnInplaceAddmm

## 产品支持情况

<!-- npu="960" id1 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id7 -->

## 功能说明

- 接口功能：计算α乘以mat1与mat2的乘积，再与β和self的乘积求和。
- 计算公式：

  $$
  out = β self + α (mat1 @ mat2)
  $$

- 示例：
  * 对于aclnnAddmm接口，self的shape是[1, n]，mat1的shape是[m, k]，mat2的shape是[k, n]，mat1和mat2的矩阵乘的结果shape是[m, n]，self的shape能broadcast到[m, n]。
  * 对于aclnnAddmm接口，self的shape是[m, 1]，mat1的shape是[m, k]，mat2的shape是[k, n]，mat1和mat2的矩阵乘的结果shape是[m, n]，self的shape能broadcast到[m, n]。
  * 对于aclnnAddmm接口，self的shape是[m, n]，mat1的shape是[m, k]，mat2的shape是[k, n]，mat1和mat2的矩阵乘的结果shape是[m, n]。
  * 对于aclnnInplaceAddmm接口，直接在输入张量selfRef的内存中存储计算结果，selfRef的shape是[m, n]，mat1的shape是[m, k]，mat2的shape是[k, n]。

## 函数原型

- aclnnAddmm和aclnnInplaceAddmm实现相同的功能，使用区别如下，请根据自身实际场景选择合适的算子。
  - aclnnAddmm：需新建一个输出张量对象存储计算结果。
  - aclnnInplaceAddmm：无需新建输出张量对象，直接在输入张量的内存中存储计算结果。
- 每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnAddmmGetWorkspaceSize”或者“aclnnInplaceAddmmGetWorkspaceSize”接口获取入参并根据计算流程计算所需workspace大小，再调用“aclnnAddmm”或者“aclnnInplaceAddmm”接口执行计算。

```cpp
aclnnStatus aclnnAddmmGetWorkspaceSize(
  const aclTensor *self,
  const aclTensor *mat1,
  const aclTensor *mat2,
  const aclScalar *beta,
  const aclScalar *alpha,
  aclTensor       *out,
  int8_t          cubeMathType,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnAddmm(
  void           *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream    stream)
```

```cpp
aclnnStatus aclnnInplaceAddmmGetWorkspaceSize(
  const aclTensor *selfRef,
  const aclTensor *mat1,
  const aclTensor *mat2,
  const aclScalar *beta,
  const aclScalar *alpha,
  int8_t          cubeMathType,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnInplaceAddmm(
  void           *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream    stream)
```

## aclnnAddmmGetWorkspaceSize

- **参数说明**
  <table style="undefined;table-layout: fixed; width: 1563px"><colgroup>
  <col style="width: 153px">
  <col style="width: 123px">
  <col style="width: 232px">
  <col style="width: 437px">
  <col style="width: 203px">
  <col style="width: 120px">
  <col style="width: 149px">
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
      <td rowspan="2">self</td>
      <td rowspan="2">输入</td>
      <td rowspan="2">表示bias矩阵，公式中的self。</td>
      <td>数据类型需要与mat1@mat2满足数据类型推导规则（参见<a href="../../../docs/zh/context/deduction_relationship.md">互推导关系</a>和<a href="#约束说明">约束说明</a>）。</td>
      <td rowspan="2">BFLOAT16、FLOAT16、FLOAT32</td>
      <td rowspan="2">ND</td>
      <td rowspan="2">1~2</td>
      <td rowspan="2">√</td>
    </tr>
    <tr><td>需要与mat1@mat2满足<a href="../../../docs/zh/context/broadcast_relationship.md">broadcast关系</a>。</td></tr>
    <tr>
      <td rowspan="4">mat1</td>
      <td rowspan="4">输入</td>
      <td rowspan="4">表示矩阵乘的第一个矩阵，公式中的mat1。</td>
      <td>数据类型需要与mat2满足数据类型推导规则（参见<a href="../../../docs/zh/context/deduction_relationship.md">互推导关系</a>和<a href="#约束说明">约束说明</a>）。</td>
      <td rowspan="4">BFLOAT16、FLOAT16、FLOAT32</td>
      <td rowspan="4">ND</td>
      <td rowspan="4">2</td>
      <td rowspan="4">√</td>
    </tr>
      <tr><td>mat1@mat2的结果需要与self满足<a href="../../../docs/zh/context/broadcast_relationship.md">broadcast关系</a>。</td></tr>
      <tr><td>mat1的逻辑shape为（m，k）。</td></tr>
      <tr><td>例如，将（k，m）的矩阵转置后，传入逻辑shape为（m，k）的视图及其stride。</td></tr>
    <tr>
      <td rowspan="5">mat2</td>
      <td rowspan="5">输入</td>
      <td rowspan="5">表示矩阵乘的第二个矩阵，公式中的mat2。</td>
      <td>数据类型需要与mat1满足数据类型推导规则（参见<a href="../../../docs/zh/context/deduction_relationship.md">互推导关系</a>和<a href="#约束说明">约束说明</a>）。</td>
      <td rowspan="5">BFLOAT16、FLOAT16、FLOAT32</td>
      <td rowspan="5">ND</td>
      <td rowspan="5">2</td>
      <td rowspan="5">√</td>
    </tr>
      <tr><td>mat2的Reduce维度需要与mat1的Reduce维度大小相等。</td></tr>
      <tr><td>mat1@mat2的结果需要与self满足<a href="../../../docs/zh/context/broadcast_relationship.md">broadcast关系</a>。</td></tr>
      <tr><td>mat2的逻辑shape为（k，n）。</td></tr>
      <tr><td>例如，将（n，k）的矩阵转置后，传入逻辑shape为（k，n）的视图及其stride。</td></tr>
    <tr>
      <td>beta(β)</td>
      <td>输入</td>
      <td>表示公式中的β。</td>
      <td>-</td>
      <td>FLOAT、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha(α)</td>
      <td>输入</td>
      <td>表示公式中的α。</td>
      <td>-</td>
      <td>FLOAT、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>表示Addmm计算的输出矩阵，公式中的out，即β·self+α·(mat1@mat2)的结果。</td>
      <td>数据类型需要与self与mat1@mat2推导之后的数据类型保持一致（参见<a href="../../../docs/zh/context/deduction_relationship.md">互推导关系</a>和<a href="#约束说明">约束说明</a>）。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>cubeMathType</td>
      <td>输入</td>
      <td>用于指定Cube单元的计算逻辑。</td>
      <td>如果输入的数据类型存在互推导关系，该参数默认对互推导后的数据类型进行处理。支持的枚举值如下：<ul>
        <li>0：KEEP_DTYPE，保持输入的数据类型进行计算。</li>
        <li>1：ALLOW_FP32_DOWN_PRECISION，支持将输入数据降精度计算。</li>
        <li>2：USE_FP16，支持将输入降精度至FLOAT16计算。</li>
        <li>3：USE_HF32，支持将输入降精度至数据类型HFLOAT32计算。</li>
        <li>4：USE_FP32_ADD，支持使用高精度方式进行计算。</li></ul>
      </td>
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

  <!-- npu="910,310p" id8 -->
  - <term>Atlas训练系列产品</term>、<term>Atlas推理系列产品</term>：
    - 不支持BFLOAT16数据类型。
    - 当输入数据类型为FLOAT32时不支持cubeMathType=0。
    - cubeMathType=1，当输入数据类型为FLOAT32时，会转换为FLOAT16计算，当输入为其他数据类型时不做处理。
    - 不支持cubeMathType=3、4。
  <!-- end id8 -->
  <!-- npu="A3,910b" id9 -->
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：
    - cubeMathType=1，当输入数据类型为FLOAT32时，会转换为HFLOAT32计算，当输入为其他数据类型时不做处理。
    - cubeMathType=2，当mat1和mat2均为BFLOAT16时，该选项不生效。
    - cubeMathType=3，当输入数据类型为FLOAT32时，使用HFLOAT32计算。当mat1和mat2同为FLOAT16或同为BFLOAT16时，该选项不生效。
    - cubeMathType=4，当self、mat1和mat2均为FLOAT16或均为BFLOAT16时，矩阵乘与bias相加过程使用FLOAT32中间结果计算，支持self相对矩阵乘结果进行broadcast，输出数据类型由out指定；当输入数据类型为FLOAT32且k轴大于2048时，会使用分组累加进行计算。
  <!-- end id9 -->
  <!-- npu="960,950" id10 -->
  - <term>Ascend 960DT系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：
    - cubeMathType=1，当输入数据类型为FLOAT32时，会转换为HFLOAT32计算，当输入为其他数据类型时不做处理。
    - cubeMathType=2，当mat1和mat2均为BFLOAT16时，该选项不生效。
    - cubeMathType=3，当输入数据类型为FLOAT32时，使用HFLOAT32计算。当mat1和mat2同为FLOAT16或同为BFLOAT16时，该选项不生效。
    - cubeMathType=4，当输入数据类型为FLOAT16/BFLOAT16时，addmm过程会升精度计算；当输入数据类型为FLOAT32时，会使用vector核进行计算以提升结果精度（该方式在部分场景下可能导致算子性能下降）。

  <!-- end id10 -->

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现如下场景时报错：
  <table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
    <col style="width: 283px">
    <col style="width: 120px">
    <col style="width: 747px">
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
        <td>传入的self、mat1、mat2、beta、alpha或out是空指针。</td>
      </tr>
      <tr>
        <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="4">161002</td>
        <td>self、mat1、mat2或out的数据类型不在支持的范围之内，或self的数据格式为FRACTAL_NZ。</td>
      </tr>
      <tr>
        <td>mat1和mat2不满足相乘条件。</td>
      </tr>
      <tr>
        <td>out和mat1@mat2 shape不一致。</td>
      </tr>
      <tr>
        <td>cubeMathType取值不符合当前产品的要求。</td>
      </tr>
    </tbody>
    </table>

<!-- npu="960,950" id18 -->
- <term>Ascend 960DT系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：cubeMathType不在[0, 4]范围内时，第一段接口返回ACLNN_ERR_PARAM_INVALID。
<!-- end id18 -->

## aclnnAddmm

- **参数说明**
  <table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 168px">
  <col style="width: 128px">
  <col style="width: 854px">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnAddmmGetWorkspaceSize获取。</td>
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

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## aclnnInplaceAddmmGetWorkspaceSize

- **参数说明**
  <table style="undefined;table-layout: fixed; width: 1563px"><colgroup>
  <col style="width: 153px">
  <col style="width: 123px">
  <col style="width: 232px">
  <col style="width: 437px">
  <col style="width: 203px">
  <col style="width: 120px">
  <col style="width: 149px">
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
      <td>selfRef</td>
      <td>输入/输出</td>
      <td>作为公式中的self参与计算，结果原地写回selfRef。</td>
      <td><ul><li>数据类型需要与mat1@mat2满足数据类型推导规则（参见<a href="../../../docs/zh/context/deduction_relationship.md">互推导关系</a>和<a href="#约束说明">约束说明</a>）。</li>
      <li>需要selfRef和mat1@mat2的shape一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>mat1</td>
      <td>输入</td>
      <td>表示矩阵乘的第一个矩阵，公式中的mat1。</td>
      <td><ul><li>数据类型需要与selfRef满足数据类型推导规则（参见<a href="../../../docs/zh/context/deduction_relationship.md">互推导关系</a>和<a href="#约束说明">约束说明</a>）。</li><li>mat1的Reduce维度需要与mat2的Reduce维度大小相等。</li><li>mat1@mat2的结果shape需要与selfRef一致。</li> </ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>mat2</td>
      <td>输入</td>
      <td>表示矩阵乘的第二个矩阵，公式中的mat2。</td>
      <td><ul><li>数据类型需要与selfRef满足数据类型推导规则（参见<a href="../../../docs/zh/context/deduction_relationship.md">互推导关系</a>和<a href="#约束说明">约束说明</a>）。</li><li>mat2的Reduce维度需要与mat1的Reduce维度大小相等。</li><li>mat1@mat2的结果shape需要与selfRef一致。</li> </ul>
      </td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>beta(β)</td>
      <td>输入</td>
      <td>表示公式中的β。</td>
      <td>-</td>
      <td>FLOAT、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha(α)</td>
      <td>输入</td>
      <td>表示公式中的α。</td>
      <td>-</td>
      <td>FLOAT、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cubeMathType</td>
      <td>输入</td>
      <td>用于指定Cube单元的计算逻辑。</td>
      <td>如果输入的数据类型存在互推导关系，该参数默认对互推导后的数据类型进行处理。支持的枚举值如下：<ul>
        <li>0：KEEP_DTYPE，保持输入的数据类型进行计算。</li>
        <li>1：ALLOW_FP32_DOWN_PRECISION，支持将输入数据降精度计算。</li>
        <li>2：USE_FP16，支持将输入降精度至FLOAT16计算。</li>
        <li>3：USE_HF32，支持将输入降精度至数据类型HFLOAT32计算。</li>
        <li>4：USE_FP32_ADD，支持使用高精度方式进行计算。</li></ul>
      </td>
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

  <!-- npu="910,310p" id11 -->
  - <term>Atlas训练系列产品</term>、<term>Atlas推理系列产品</term>：
    - 不支持BFLOAT16数据类型。
    - 当输入数据类型为FLOAT32时不支持cubeMathType=0。
    - cubeMathType=1，当输入数据类型为FLOAT32时，会转换为FLOAT16计算，当输入为其他数据类型时不做处理。
    - 不支持cubeMathType=3、4。
  <!-- end id11 -->
  <!-- npu="A3,910b" id12 -->
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：
    - cubeMathType=1，当输入数据类型为FLOAT32时，会转换为HFLOAT32计算，当输入为其他数据类型时不做处理。
    - cubeMathType=2，当mat1和mat2均为BFLOAT16时，该选项不生效。
    - cubeMathType=3，当输入数据类型为FLOAT32时，使用HFLOAT32计算。当mat1和mat2同为FLOAT16或同为BFLOAT16时，该选项不生效。
    - cubeMathType=4，当selfRef、mat1和mat2均为FLOAT16或均为BFLOAT16时，矩阵乘与bias相加过程使用FLOAT32中间结果计算；当输入数据类型为FLOAT32且k轴大于2048时，会使用分组累加进行计算。
  <!-- end id12 -->
  <!-- npu="960,950" id13 -->
  - <term>Ascend 960DT系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：
    - cubeMathType=1，当输入数据类型为FLOAT32时，会转换为HFLOAT32计算，当输入为其他数据类型时不做处理。
    - cubeMathType=2，当mat1和mat2均为BFLOAT16时，该选项不生效。
    - cubeMathType=3，当输入数据类型为FLOAT32时，使用HFLOAT32计算。当mat1和mat2同为FLOAT16或同为BFLOAT16时，该选项不生效。
    - cubeMathType=4，当输入数据类型为FLOAT16/BFLOAT16时，原地计算的中间精度见约束说明。当输入数据类型为FLOAT32时，会使用vector核进行计算以提升结果精度（该方式在部分场景下可能导致算子性能下降）。

  <!-- end id13 -->

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现如下场景时报错：
  <table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
      <col style="width: 283px">
      <col style="width: 120px">
      <col style="width: 747px">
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
          <td>传入的selfRef、mat1、mat2、beta或alpha是空指针。</td>
        </tr>
        <tr>
          <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
          <td rowspan="4">161002</td>
          <td>selfRef、mat1或mat2的数据类型不在支持的范围之内，或selfRef的数据格式为FRACTAL_NZ。</td>
        </tr>
        <tr>
          <td>mat1和mat2不满足相乘条件。</td>
        </tr>
        <tr>
          <td>selfRef的维度不是二维，或shape与mat1@mat2的结果不一致。</td>
        </tr>
        <tr>
          <td>cubeMathType取值不符合当前产品的要求。</td>
        </tr>
      </tbody>
      </table>

<!-- npu="960,950" id19 -->
- <term>Ascend 960DT系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：cubeMathType不在[0, 4]范围内时，第一段接口返回ACLNN_ERR_PARAM_INVALID。
<!-- end id19 -->

## aclnnInplaceAddmm

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 168px">
  <col style="width: 128px">
  <col style="width: 854px">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnInplaceAddmmGetWorkspaceSize获取。</td>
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

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性说明：

  <!-- npu="910,310p" id14 -->
  - <term>Atlas训练系列产品</term>、<term>Atlas推理系列产品</term>：aclnnAddmm&aclnnInplaceAddmm默认非确定性实现，支持通过aclrtSetSysParamOpt开启确定性。
  <!-- end id14 -->
  <!-- npu="A3,910b" id20 -->
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>支持通过进程级aclrtSetSysParamOpt接口开启确定性。未配置该运行时选项时，进程级默认值为`ACL_OPT_DETERMINISTIC=0`，表示关闭。在调用算子前，按确定性计算需求将`ACL_OPT_DETERMINISTIC`设置为1。
  <!-- end id20 -->
  <!-- npu="960,950" id15 -->
  - <term>Ascend 960DT系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：aclnnAddmm&aclnnInplaceAddmm默认确定性实现。

  <!-- end id15 -->

<!-- npu="960,950" id16 -->
- <term>Ascend 960DT系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：
  - 当mat1和mat2的数据类型同为FLOAT16或同为BFLOAT16时，两个接口的计算精度如下。aclnnInplaceAddmm仅适用二维self的规则，其中self和out均指selfRef。
    - self为一维Tensor：
      - out的数据类型为FLOAT32时，MatMul使用FLOAT32累加，beta×self、alpha×(mat1@mat2)以及两部分相加的中间结果均使用FLOAT32，最终结果以FLOAT32写入out。
      - self的shape为[n]且alpha=1、beta=1时，self直接作为MatMul的bias输入，加法在MatMul内部完成。
      - out的数据类型为FLOAT16或BFLOAT16时，设置cubeMathType=4不会使中间计算结果使用FLOAT32。
    - self为二维Tensor：
      - out的数据类型为FLOAT32时，MatMul使用FLOAT32累加，beta×self、alpha×(mat1@mat2)以及两部分相加的中间结果均使用FLOAT32，最终结果以FLOAT32写入out。
      - out的数据类型为FLOAT16或BFLOAT16且cubeMathType=4时，上述中间结果使用FLOAT32，最终结果转换为out指定的数据类型。
      - out的数据类型为FLOAT16或BFLOAT16且cubeMathType不为4时，中间结果不会转换为FLOAT32。
      - self的shape为[1, n]且alpha=1、beta=1时，self直接作为MatMul的bias输入，加法在MatMul内部完成。

  - aclnnInplaceAddmm将结果转换为selfRef的数据类型后写回。例如，FLOAT32计算结果写入FLOAT16类型的selfRef时可能损失精度。
  - 使用MatMulV3执行矩阵乘时，M、N、K的上限均为INT32_MAX（2147483647）。超限时，获取workspace大小可能失败并返回561103。

<!-- end id16 -->
- 两个接口的边界值说明（原地接口中的self和out均指selfRef）：
  - 参数校验通过后，若self为空Tensor或M、N中任一为0，则直接返回，不写入out。
  - 其他情况下，若α和β均为0，则输出全0。否则，若K为0，则将β × self广播到[M, N]后写入out。
  - K非零时，α为0则跳过矩阵乘项，β为0则跳过self项。被跳过项中的NaN不会传播到结果，各参数仍须通过校验。
  - α和β作为乘数时可能转换为FLOAT32，大整数可能损失精度。例如，2147483649转换为FLOAT32后为2147483648。

- 计算一致性说明

  <!-- npu="910,310p" id17 -->
  - <term>Atlas训练系列产品</term>、<term>Atlas推理系列产品</term>：
    - 当开启强一致性计算功能时，计算结果是确定的，多次执行将产生相同的输出。此外，计算结果与数据的位置无关。
    - aclnnAddmm&aclnnInplaceAddmm默认非一致性实现，支持通过aclrtSetSysParamOpt开启一致性。
    - 例如，在进行矩阵乘时，不同基本块的累加顺序可能不同，这可能会导致相同数据在不同行的计算结果出现细微差异。然而，在开启强一致性计算的情况下，即使在不同的行中，只要输入相同，计算结果也将相同。

  <!-- end id17 -->

## 调用示例

以下示例依次调用aclnnAddmm和aclnnInplaceAddmm。调用aclnnInplaceAddmm时，将shape为[2, 4]的self作为selfRef传入。执行并同步stream后，从selfDeviceAddr回读原地计算结果。

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_addmm.h"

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
  // 1.（固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  std::vector<int64_t> selfShape = {2, 4};
  std::vector<int64_t> mat1Shape = {2, 3};
  std::vector<int64_t> mat2Shape = {3, 4};
  std::vector<int64_t> outShape = {2, 4};
  void* selfDeviceAddr = nullptr;
  void* mat1DeviceAddr = nullptr;
  void* mat2DeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  aclTensor* self = nullptr;
  aclTensor* mat1 = nullptr;
  aclTensor* mat2 = nullptr;
  aclScalar* alpha = nullptr;
  aclScalar* beta = nullptr;
  aclTensor* out = nullptr;
  std::vector<float> selfHostData = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<float> mat1HostData = {1, 1, 1, 2, 2, 2};
  std::vector<float> mat2HostData = {1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4};
  std::vector<float> outHostData(8, 0);
  int8_t cubeMathType = 1;
  float alphaValue = 1.2f;
  float betaValue = 1.0f;
  // 创建self aclTensor
  ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建mat1 aclTensor
  ret = CreateAclTensor(mat1HostData, mat1Shape, &mat1DeviceAddr, aclDataType::ACL_FLOAT, &mat1);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建mat2 aclTensor
  ret = CreateAclTensor(mat2HostData, mat2Shape, &mat2DeviceAddr, aclDataType::ACL_FLOAT, &mat2);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建alpha aclScalar
  alpha = aclCreateScalar(&alphaValue,aclDataType::ACL_FLOAT);
  CHECK_RET(alpha != nullptr, return -1);
  // 创建beta aclScalar
  beta = aclCreateScalar(&betaValue,aclDataType::ACL_FLOAT);
  CHECK_RET(beta != nullptr, return -1);
  // 创建out aclTensor
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用CANN算子库API，需要修改为具体的API名称
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;

  // 调用aclnnAddmm第一段接口
  ret = aclnnAddmmGetWorkspaceSize(self, mat1, mat2, beta, alpha, out, cubeMathType, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddmmGetWorkspaceSize failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);
  }
  // 调用aclnnAddmm第二段接口
  ret = aclnnAddmm(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddmm failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);

  // 4.（固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  auto size = GetShapeSize(outShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  // aclnnInplaceAddmm
  // step3调用CANN算子库API
  LOG_PRINT("\ntest aclnnInplaceAddmm\n");
  // 调用aclnnInplaceAddmm第一段接口
  ret = aclnnInplaceAddmmGetWorkspaceSize(self, mat1, mat2, beta, alpha, cubeMathType, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInplaceAddmmGetWorkspaceSize failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);
  }
  // 调用aclnnInplaceAddmm第二段接口
  ret = aclnnInplaceAddmm(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInplaceAddmm failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);

  // step4（固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);

  // step5获取输出的值，将device侧内存上的结果拷贝至host侧
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), selfDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
  aclDestroyTensor(self);
  aclDestroyTensor(mat1);
  aclDestroyTensor(mat2);
  aclDestroyScalar(beta);
  aclDestroyScalar(alpha);
  aclDestroyTensor(out);

  // 7.释放device资源，需要根据具体API的接口定义修改
  aclrtFree(selfDeviceAddr);
  aclrtFree(mat1DeviceAddr);
  aclrtFree(mat2DeviceAddr);
  aclrtFree(outDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}
```
