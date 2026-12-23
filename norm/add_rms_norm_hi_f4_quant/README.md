# AddRmsNormHiF4Quant

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     ×    |
|  <term>Atlas A3系列产品</term>   |     ×    |
|  <term>Atlas A2系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：融合算子，实现Add + RmsNorm归一化 + HiFloat4（HiF4）三层分层缩放量化的组合计算。先对两个输入做加法，再对结果进行RmsNorm归一化，最后对归一化输出进行基于块的HiF4量化，输出HIFLOAT4量化张量和对应的HIFLOAT4_SCALE缩放因子。

- 计算公式：

  1. Add操作：
     $$
     x = x_1 + x_2
     $$

  2. RmsNorm归一化：
     $$
     y = \frac{x}{\operatorname{Rms}(\mathbf{x})} \cdot gamma + beta, \quad \text{where } \operatorname{Rms}(\mathbf{x}) = \sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2 + epsilon}
     $$

     其中，$n$为归一化轴（尾轴）的元素个数，$x_i$为$x$在归一化轴上的第$i$个元素。

  3. 将RmsNorm输出在尾轴维度上按每64个元素（记为$V_{64}$）分块，对每个block独立计算HiF4量化参数。

  **Step 1：逐级求最大值**

  $$
  V_{max16}[k] = \max_{j=0}^{3}|V_{64}[4k+j]|, \quad k = 0,1,\ldots,15 \quad \text{(每相邻4个元素取绝对值最大，共16个值)}
  $$

  $$
  V_{max8}[m] = \max(V_{max16}[2m],\;V_{max16}[2m+1]), \quad m = 0,1,\ldots,7 \quad \text{(每相邻2个取最大，共8个值)}
  $$

  $$
  V_{max} = \max_{m=0}^{7}V_{max8}[m] \quad \text{(整个block的最大绝对值)}
  $$

  **Step 2：Level-1缩放因子（Ea，E6M2格式，64元素共享）**

  $$
  SF = V_{max} \times \frac{1}{7} \quad \text{(BF16常数乘法)}
  $$

  $$
  Ea = \text{Cast}_{fp8\_e6m2}(SF) \quad \text{(BF16→E6M2格式转换)}
  $$

  $$
  SF_{rec} = \frac{1}{\operatorname{Decode}_{e6m2}(Ea)} \quad \text{(E6M2缩放因子求倒数，结果为BF16)}
  $$

  Eb/Ec比较阈值由`scale_alg`选择，默认值为0：

  | scale_alg | 策略 | thd_Eb | thd_Ec |
  | :---: | :--- | :---: | :---: |
  | 0 | mse_first | 4 | 2 |
  | 1 | unbiased | 3.75 | 1.875 |

  **Step 3：Level-2缩放因子（Eb，E1M0格式，8元素共享）**

  $$
  Eb[m] = \begin{cases}1, & V_{max8}[m] \times SF_{rec} \geq thd_{Eb} \\ 0, & \text{otherwise}\end{cases}, \quad m = 0,1,\ldots,7
  $$

  **Step 4：Level-3缩放因子（Ec，E1M0格式，4元素共享）**

  $$
  Ec[k] = \begin{cases}1, & V_{max16}[k] \times SF_{rec} \times 2^{-Eb[\lfloor k/2 \rfloor]} \geq thd_{Ec} \\ 0, & \text{otherwise}\end{cases}, \quad k = 0,1,\ldots,15
  $$

  **Step 5：量化输出（S1P2格式，溢出饱和）**

  $$
  V_{in} = V_{64} \times SF_{rec} \times 2^{-Eb} \times 2^{-Ec} \quad \text{(逐元素缩放)}
  $$

  $$
  yOut = \text{SatCast}_{fp4x2\_s1p2}(V_{in}) \quad \text{(BF16→S1P2格式转换，溢出饱和)}
  $$

  **输出scale组装**：每个block的scale为HIFLOAT4_SCALE类型，由Ea（E6M2）、Eb（8-bit packed）、Ec（16-bit packed）组合编码而成，共4字节（32-bit）。

- 三层缩放因子格式说明：

  | 缩放因子 | 格式 | 位宽 | 共享粒度 |
  | :---: | :---: | :---: | :---: |
  | Ea (Block Scale) | E6M2 | 8-bit | 64元素共享 |
  | Eb (Sub-block Scale) | E1M0 | 1-bit | 8元素共享 |
  | Ec (Micro-block Scale) | E1M0 | 1-bit | 4元素共享 |

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 380px">
  <col style="width: 250px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x1</td>
      <td>输入</td>
      <td>Device侧的Tensor，归一化过程中的源数据张量1。对应公式中x1。支持非连续的Tensor，支持空Tensor。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>Device侧的Tensor，归一化过程中的源数据张量2。对应公式中x2。shape和数据类型需与x1一致。支持非连续的Tensor，支持空Tensor。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>输入</td>
      <td>Device侧的Tensor，归一化过程中的权重张量。对应公式中gamma。shape为一维，需与x1尾轴匹配。支持非连续的Tensor，支持空Tensor。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>可选输入</td>
      <td>Device侧的Tensor，归一化过程中的偏置项。对应公式中beta。可选参数，支持传入空指针；如果提供，shape和数据类型需与gamma一致。支持非连续的Tensor，支持空Tensor。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>可选属性</td>
      <td>添加到分母中的值，确保数值稳定。默认值为1e-6。</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>output_rstd</td>
      <td>可选属性</td>
      <td>是否输出有效的rstd。支持True和False，默认值为False。当为False时，rstd为无效占位输出。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale_alg</td>
      <td>可选属性</td>
      <td>HiF4 Eb/Ec比较阈值策略。仅支持0和1，默认值为0。0为mse_first，阈值为4和2；1为unbiased，阈值为3.75和1.875。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>Device侧的Tensor，归一化并HiF4量化后的结果，S1P2格式。shape与x1一致。支持空Tensor。</td>
      <td>HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输出</td>
      <td>Device侧的Tensor，x1和x2的和。shape和数据类型与x1一致。支持空Tensor。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>输出</td>
      <td>Device侧的Tensor，三层缩放因子打包输出。shape为x1的shape在尾轴替换为ceil(x1尾轴/64)，末尾追加维1，即rank比x1多1。存储打包的三层缩放因子（每Block 4字节：Ea + Eb + Ec打包）。支持空Tensor。</td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rstd</td>
      <td>输出</td>
      <td>Device侧的Tensor，归一化后的标准差的倒数。当output_rstd为True时，shape与x1的shape前几维一致（不需要norm的维度），最后一维为1。当output_rstd为False时，rstd为无效占位输出。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## 约束说明

- ACLNN和GE图模式的输入x1、x2支持1-7维张量，支持空Tensor，shape需完全相同。
- PyTorch接口的输入x1、x2支持2-7维张量。
- 输入x1尾轴的值必须为64的倍数。
- gamma只能为一维，轴长等于x1的尾轴大小；数据类型只能和x1保持一致或者为FLOAT32。
- beta（若提供）需与gamma同shape同类型，数据类型只能和x1保持一致或者为FLOAT32。
- 输出y为HIFLOAT4格式（S1P2），每2个4-bit元素打包存储为1个字节；在ACLNN和GE图模式下逻辑shape与x1一致，在PyTorch接口下以uint8返回且尾轴长度为x1尾轴长度的一半。
- 输出scale为HIFLOAT4_SCALE格式，rank(scale) = rank(x1) + 1，shape[-2] = ceil(x1.shape[-1] / 64)，shape[-1] = 1，其余维度与x1一致。
- 空Tensor场景下，若x1仅尾轴长度为0且output_rstd为True，则rstd输出元素为NaN。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| aclnn API | [test_aclnn_add_rms_norm_hi_f4_quant](examples/arch92/test_aclnn_add_rms_norm_hi_f4_quant.cpp) | 通过[aclnnAddRmsNormHiF4Quant](docs/aclnnAddRmsNormHiF4Quant.md)接口调用AddRmsNormHiF4Quant算子。 |
| GE图模式 | - | 通过[算子IR](op_graph/add_rms_norm_hi_f4_quant_proto.h)构图方式调用AddRmsNormHiF4Quant算子。 |
| PyTorch API | - | 通过[cann_ops_nn.add_rms_norm_hi_f4_quant](docs/torchapi_add_rms_norm_hi_f4_quant.md)接口调用AddRmsNormHiF4Quant算子。 |
