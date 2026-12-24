# LRNGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960PR系列产品</term>   |     √    |
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：LRNGrad算子计算LRN（局部响应归一化）的反向梯度，语义与TensorFlow的`LRNGrad`对齐：输入按NCHW布局组织，归一化窗口沿C维滑动，D从输入`x`重算（真值源），`y`仅参与交叉项。
- kernel实现形态：各注册平台均为**PyPTO DSL**（`op_kernel/lrn_grad.py`），经`enable_pypto_kernel`在configure阶段做codegen，并以pypto opc形式交付。
- 计算公式：

$$
D_j = b + \alpha\sum_{k \in W(j)} x_k^2, \quad W(j) = [\max(0, j-r),\ \min(C-1, j+r)]
$$

$$
z_j = g_j \cdot D_j^{-\beta} - 2\alpha\beta \cdot x_j \sum_{k \in W(j)} \frac{y_k\, g_k}{D_k}
$$

其中`r`对应属性`depth_radius`（窗口半径，窗口宽=2r+1），`b`、α、β分别对应属性`bias`、`alpha`、`beta`，`g`、`x`、`y`分别对应输入`grads`、`x`、`y`。

- fp16输入：片上中间计算一律使用fp32，出口窄化回fp16。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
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
      <td>grads</td>
      <td>输入</td>
      <td>上游梯度dL/dy，公式中的g。</td>
      <td>FLOAT16、FLOAT32</td>
      <td>NCHW、ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>LRN前向输入，D的真值源，公式中的x。</td>
      <td>FLOAT16、FLOAT32</td>
      <td>NCHW、ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输入</td>
      <td>LRN前向输出，仅参与交叉项，公式中的y。</td>
      <td>FLOAT16、FLOAT32</td>
      <td>NCHW、ND</td>
    </tr>
    <tr>
      <td>z</td>
      <td>输出</td>
      <td>反向梯度dL/dx，公式中的z，与grads同形同型。</td>
      <td>FLOAT16、FLOAT32</td>
      <td>NCHW、ND</td>
    </tr>
    <tr>
      <td>depth_radius</td>
      <td>可选属性</td>
      <td>归一化窗口半径，窗口宽=2*depth_radius+1，公式中的r。<ul><li>默认值为5。</li></ul></td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>bias</td>
      <td>可选属性</td>
      <td>分母常数项，公式中的b。<ul><li>默认值为1.0。</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>可选属性</td>
      <td>缩放系数，TF语义不除窗口宽，公式中的α。<ul><li>默认值为1.0。</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>可选属性</td>
      <td>幂指数，公式中的β。<ul><li>默认值为0.5。</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
  </tbody></table>

  - ND格式张量按(N, C, H, W)序解读。TensorFlow原生`LRNGrad`要求NHWC排布、窗口沿末轴（C）滑动；用`tf.raw_ops.LRNGrad`与本算子对拍时，须先把NCHW输入转置为NHWC再调用。

## 约束说明

- 输入`grads/x/y`与输出`z`须同形同型，且均为4维。
- fp16输入的中间计算使用fp32，出口窄化回fp16。
- fp16输出在subnormal区间（|z|<2^-14）的舍入与编码正确：离线编译产物在该区间的输出与正确舍入的参考逐位一致。
- `beta`取值很大（约≥100）时，`D^(-beta)`对f32的ln/exp舍入高度敏感，fp16输出在±65504饱和边界附近的少量元素可能与TensorFlow结果不一致。

  <table style="undefined;table-layout: fixed; width: 909px"><colgroup>
    <col style="width: 125px">
    <col style="width: 182px">
    <col style="width: 602px">
    </colgroup>
    <thead>
      <tr>
        <th>规格项</th>
        <th>规格</th>
        <th>规格说明</th>
      </tr>
    </thead>
    <tbody>
    <tr>
      <td>depth_radius</td>
      <td>0~48</td>
      <td>窗口半径，窗口宽=2*depth_radius+1；host tiling按覆盖半径的最小RadiusCap桶选择tiling key。</td>
    </tr>
    <tr>
      <td>bias/alpha/beta</td>
      <td>有限正数</td>
      <td>D≥bias&gt;0是ln/exp数值稳定与无除零的前提；NaN、±Inf或非正值由host tiling校验拒绝。交叉项系数2*alpha*beta由host以f64计算后窄化为f32，超出float范围时为±Inf并按IEEE语义传播（与TensorFlow在f32下计算该系数的行为一致）。</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>FLOAT16/FLOAT32</td>
      <td>输入输出同dtype；fp16中间计算使用fp32。</td>
    </tr>
    <tr>
      <td>shape</td>
      <td>4维</td>
      <td>NCHW布局（或按NCHW序的ND），三输入与输出同形；通道/空间尾块与空batch由tiling自适应切分。</td>
    </tr>
    </tbody>
    </table>

## 调用说明

| 调用方式   | 调用样例           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| GE图模式 | [test_geir_lrn_grad](examples/test_geir_lrn_grad.cpp) | 通过[算子IR](op_graph/lrn_grad_proto.h)构图（RunGraph）方式调用LRNGrad算子，覆盖fp16/fp32与多个depth_radius桶共8用例。 |
