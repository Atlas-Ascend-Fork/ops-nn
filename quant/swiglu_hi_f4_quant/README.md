# SwigluHiF4Quant

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | × |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |
| <term>KirinX90处理器系列产品</term> | × |
| <term>Kirin9030处理器系列产品</term> | × |

## 功能说明

- 算子功能：融合算子，实现SwiGLU激活函数与HiFloat4块量化的组合计算。先对输入计算SwiGLU激活函数，然后对结果进行基于块的HiFloat4量化，输出FP4量化张量和对应的HIFLOAT4_SCALE缩放因子。

- swiglu_mode为0时的计算公式：

  $$
  swigluOut_i = Swish(A_i) \times B_i
  $$

  $$
  y, hif4Scale = HiF4Quant(swigluOut_i)
  $$

  其中，$A_i$表示$x_i$的前半部分（或后半部分，由activate_left决定），$B_i$表示$x_i$的另一半部分。

- swiglu_mode为1时的计算公式：

  $$
  x\_glu = x\_glu.clamp(max=clamp_limit)
  $$

  $$
  x\_linear = x\_linear.clamp(min=-clamp_limit, max=clamp_limit)
  $$

  $$
  out\_glu = x\_glu \times sigmoid(glu_alpha \times x\_glu)
  $$

  $$
  swigluOut_i = out\_glu \times (x\_linear + glu_bias)
  $$

  $$
  y, hif4Scale = HiF4Quant(swigluOut_i)
  $$

  其中，$x\_glu$表示$x_i$的偶数索引部分，$x\_linear$表示$x_i$的奇数索引部分。

- HiFloat4量化逻辑（block-wise，block size = 64，以下公式中Level-2/3判定阈值以scale_alg=0（mse_first）为例，scale_alg=1（unbiased）时阈值改为3.75/1.875）：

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

  **Step 3：Level-2缩放因子（8个E1，每8个元素共享1个）**

  $$
  E1\_8[m] = \begin{cases} 1, & V_{max8}[m] \times SF_{rec} \geq 4 \\ 0, & \text{otherwise} \end{cases}, \quad m = 0,1,\ldots,7
  $$

  **Step 4：Level-3缩放因子（16个E1，每4个元素共享1个）**

  $$
  E1\_16[k] = \begin{cases} 1, & V_{max16}[k] \times SF_{rec} \times 2^{-E1\_8[\lfloor k/2 \rfloor]} \geq 2 \\ 0, & \text{otherwise} \end{cases}, \quad k = 0,1,\ldots,15
  $$

  **Step 5：量化输出（E1M2格式，溢出饱和）**

  $$
  V_{in} = V_{64} \times SF_{rec} \times 2^{-E1\_8} \times 2^{-E1\_16} \quad \text{(逐元素缩放)}
  $$

  $$
  y = \text{SatCast}_{fp4x2\_e1m2}(V_{in}) \quad \text{(BF16→E1M2格式转换，溢出饱和)}
  $$

  **输出scale组装**：每个block的scale为HIFLOAT4_SCALE类型，由e8（E6M2）、E1\_8（8-bit）、E1\_16（16-bit）组合编码而成，共4字节 = 32-bit。

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 120px">
  <col style="width: 100px">
  <col style="width: 380px">
  <col style="width: 280px">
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
      <td>x</td>
      <td>输入</td>
      <td>输入张量，在activate_dim维度上的尺寸必须是2的倍数，最后一维必须能被128整除</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>group_index</td>
      <td>可选输入</td>
      <td>MoE分组索引，1维张量，shape[groupNum]，1 ≤ groupNum ≤ 512</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>activate_dim</td>
      <td>属性</td>
      <td>SwiGLU的分割维度，当前仅支持x的最后一轴，可传 -1或x的维数减1</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>activate_left</td>
      <td>属性</td>
      <td>表示SwiGLU时激活左半部或右半部</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>swiglu_mode</td>
      <td>属性</td>
      <td>SwiGLU计算模式：0=传统左右切分，1=奇偶分块变体</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>clamp_limit</td>
      <td>属性</td>
      <td>变体SwiGLU的门限值，swiglu_mode=1时必须大于0</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>glu_alpha</td>
      <td>属性</td>
      <td>变体SwiGLU的缩放参数，swiglu_mode=1时生效</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>glu_bias</td>
      <td>属性</td>
      <td>变体SwiGLU的偏差参数，swiglu_mode=1时生效</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>属性</td>
      <td>分块量化的轴，当前仅支持x的最后一轴，可传 -1或x的维数减1</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale_alg</td>
      <td>属性</td>
      <td>HiFloat4量化scale算法：0=mse_first（未指定时取0，有偏，Level-2/3判定阈值4/2，网格利用率高MSE更优，建议PTQ推理场景）；1=unbiased（无偏，阈值3.75/1.875即RNE中点，消除 [3.5,4)/[1.75,2)区间的饱和截断偏差，建议训练场景）</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>量化后的HiFloat4输出张量，每字节包含2个fp4x2_e1m2元素</td>
      <td>HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>输出</td>
      <td>每个量化块的FP32缩放因子，倒数第二维为ceil(y[-1] / 64)，最后一维固定为[1]</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入x支持2-7维张量，在activate_dim指定维度上的尺寸必须能被2整除。
- 输入x的最后一维必须能被128整除。
- 当前仅实现activate_dim和axis同时指向x的最后一轴的组合。对于n维输入，两个参数均可传 -1或n-1。
- HiFloat4量化的block size固定为64，不可修改。
- scale_alg仅支持0（mse_first）或1（unbiased），未指定时取0（unbiased），其他取值报错；两种模式下SF计算、scale输出格式与反量化计算完全一致。
- 输出y的最后一维等于输入x最后一维的一半。
- 输出scale的-2维为ceil(y[-1] / 64)，-1维度固定为 [1]。
- group_index所有元素之和不能大于输入x除尾轴之外剩余轴的乘积，每个元素需大于0。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :------- | :------- | :--- |
| aclnn调用 | [test_aclnn_swiglu_hi_f4_quant](./examples/arch92/test_aclnn_swiglu_hi_f4_quant.cpp) | 通过[aclnnSwigluHiF4Quant](./docs/aclnnSwigluHiF4Quant.md)接口方式调用SwigluHiF4Quant算子。 |
