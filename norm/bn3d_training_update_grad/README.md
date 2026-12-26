# BN3DTrainingUpdateGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     √    |
|  <term>Atlas推理系列产品</term>    |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：BN3DTrainingUpdateGrad是3D Batch Normalization（BN3D，对5D张量按通道归一化）训练反向传播的逐通道参数梯度归约算子。该算子把损失对BN前向输出y的梯度grads与前向输入x，结合逐通道统计量batch_mean、batch_variance，沿批与空间维（N、D、H、W）归约，得到损失对缩放参数gamma的梯度diff_scale与对偏置参数beta的梯度diff_offset。通道轴由grads的数据格式确定（NCDHW/NCHW位于dim1，NHWC位于末轴），常用于BN3D训练反向链中参数梯度的收集环节。

- float16/bfloat16输入在kernel内先升位为float32参与全部中间运算与归约，输出diff_scale/diff_offset恒为float32。

- 计算公式：

  $$
  x\_norm_{n,c,d,h,w} = \frac{x_{n,c,d,h,w} - batch\_mean_c}{\sqrt{batch\_variance_c + epsilon}}
  $$

  $$
  diff\_scale_c = \sum_{n,d,h,w} grads_{n,c,d,h,w} \cdot x\_norm_{n,c,d,h,w}
  $$

  $$
  diff\_offset_c = \sum_{n,d,h,w} grads_{n,c,d,h,w}
  $$

  其中：

  - c为通道坐标，n、(d, h, w)分别为批与空间坐标，逐通道统计量沿通道轴广播；
  - batch_variance为有偏方差口径（E[x²]−E[x]²），epsilon与前向BN3D保持一致；
  - diff_scale、diff_offset恒为float32，shape与batch_mean一致。

## 参数说明

<table style="undefined;table-layout: fixed; width: 910px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
  <col style="width: 200px">
  <col style="width: 170px">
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
      <td>损失对BN前向输出y的梯度，公式中的grads。shape、数据类型需与x完全一致；维数≥2时数据格式需与x一致。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>NCDHW、NCHW、NHWC</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>BN前向输入，公式中的x。shape、数据类型需与grads完全一致；维数≥2时数据格式需与grads一致。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>NCDHW、NCHW、NHWC</td>
    </tr>
    <tr>
      <td>batch_mean</td>
      <td>输入</td>
      <td>逐通道均值，公式中的batch_mean。shape维数0~8，至多一个非1维且该维等于grads的通道数C（如(C,)或(1,C,1,1)）。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>batch_variance</td>
      <td>输入</td>
      <td>逐通道有偏方差，公式中的batch_variance。shape维数0~8，至多一个非1维且该维等于grads的通道数C（如(C,)或(1,C,1,1)）。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>diff_scale</td>
      <td>输出</td>
      <td>损失对缩放参数gamma的梯度，公式中的diff_scale。shape与batch_mean一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>diff_offset</td>
      <td>输出</td>
      <td>损失对偏置参数beta的梯度，公式中的diff_offset。shape与batch_mean一致。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>属性</td>
      <td>可选属性，方差加的小常数，默认0.0001，需与前向BN3D一致。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## 约束说明

- grads与x的数据类型、shape必须完全一致；维数≥2时数据格式必须完全一致。
- grads/x的数据格式仅支持NCDHW、NCHW、NHWC具名格式（对应维数5、4、4；维数≥2时其它格式与维数组合均被拒绝）；维数为1时不校验grads/x格式间绑定（接受标注仍以注册格式面NCDHW/NCHW/NHWC为限）：NHWC标注下唯一维即通道维（C=该维长度），其它标注下唯一维按归约维处理（C=1，统计量须为全1形态）；0维标量输入不支持。
- batch_mean与batch_variance的shape：维数0~8，至多一个非1维且该维（若存在）等于grads的通道数C（C=1时也接受全1形态）；维数超过8或形态不符时图编译被拒绝。diff_scale与diff_offset的shape与batch_mean一致。
- batch_mean/batch_variance按ND数据排布使用，不校验其格式标注；与ND内存布局同构的标注（如shape为(1,C,1,1)的NCHW）按ND排布执行。
- 规模上限：四输入张量维数均不超过8；grads元素总数不超过int64表示范围（约9.2×10^18）。超出任一限制时图编译被拒绝。
- 输入shape描述允许-1（未定维值）与-2（未定维数）哨兵：输出shape推导对二者透传（输出跟随batch_mean的shape描述）；实际执行要求各维解析为具体非负维值，哨兵未解析时图编译被拒绝。
- 空tensor输入：批维或任一空间维为0时，归约按空和口径执行，输出为全0；通道数C=0时输出为空tensor。
- epsilon不做取值域校验：任意float32取值（含0、负值、±Inf、NaN）均被接受，并按IEEE-754语义在float32域参与运算；batch_variance+epsilon为负时，diff_scale相应通道为NaN（diff_offset不受影响）。
- 极值输入（真值或中间量超出float32可表示域）下，输出可为NaN或±Inf（float32中间运算的溢出产物，属合法结果而非错误）。
- 违反上述约束的输入在图编译阶段被Host侧校验拒绝：必选输入缺失报Invalid_Argument(E13025)；参数校验失败按类别报Invalid_Argument_Tensor_Dtype(EZ0021)、Invalid_Argument_Tensor_Shape_Dim(EZ0012/EZ0013)、Invalid_Argument_Tensor_Shape(EZ0010)、Invalid_Argument_Tensor_Shape_Size(EZ0015)、Invalid_Argument_Tensor_Format(EZ0035/EZ0018)，图编译失败并输出对应错误日志。注册格式/数据类型组合面之外的输入（如任何维数下grads/x标注为ND等未注册格式）在算子信息库匹配阶段即被拒绝，报Not_Supported_Operator(EZ3004)。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| GE图模式 | [test_geir_bn3d_training_update_grad.cpp](examples/arch35/test_geir_bn3d_training_update_grad.cpp) | 通过[算子IR](op_graph/bn3d_training_update_grad_proto.h)构图方式调用BN3DTrainingUpdateGrad算子。 |

样例的构建与运行依赖CANN开发环境与自定义算子包安装（详见仓库根README的环境准备章节）：

1. 完成CANN Toolkit安装并`source`其`set_env`环境脚本；
2. 在本仓执行`bash build.sh --pkg --soc=ascend950 --ops=bn3d_training_update_grad`构建自定义算子包并安装（`--install-path`指定安装路径），`source`安装后包内`bin/set_env.bash`；
3. 构建并运行样例：`bash build.sh --run_example bn3d_training_update_grad graph cust --soc=ascend950`（cust表示使用自定义算子包）；
4. 预期输出：图编译与执行成功，打印两个FLOAT32输出（shape为(3,)），其中diff_scale首元素为0.000000（x与batch_mean相等），diff_offset首元素为240.000000（N·D·H·W=2×4×5×6）。
