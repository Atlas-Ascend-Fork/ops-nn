# RmsNormFusionPass

## 融合模式

该规则将平方、均值归约、加epsilon、归一化和乘gamma融合为一个RmsNorm。RMS为平方均值加epsilon后的平方根，rstd为RMS的倒数。以下以x和gamma均为FLOAT32、gamma形状与归约尾维一致的双输出场景为例。

- 场景一：使用Rsqrt或Pow(-0.5)直接计算rstd，将x乘以rstd后再乘gamma。

  ![直接计算rstd后相乘](../../../docs/zh/figures/rms_norm_fusion_pass_1.png)

- 场景二：使用Sqrt或Pow(0.5)计算RMS，再用Reciprocal或Div(1, RMS)取倒数，将x乘以该倒数后再乘gamma。

  ![先计算RMS再取倒数相乘](../../../docs/zh/figures/rms_norm_fusion_pass_2.png)

- 场景三：使用Sqrt或Pow(0.5)计算RMS，将x除以RMS后再乘gamma。原图同时输出rstd时，对同一个RMS取倒数。

  ![除以RMS，并按原图需要导出rstd](../../../docs/zh/figures/rms_norm_fusion_pass_3.png)

## 使用约束

- 输入和shape约束：
  - x、gamma和y的数据格式仅支持ND。x的维数为1～8，各维度的大小不能为0。
  - gamma的shape必须为静态。gamma的维数不能超过x。将gamma与x右对齐并在左侧补1后，从最前一个归约轴到末轴，各维大小必须与x一致，此前各维大小必须为1。仅相差前导单维时，支持在RmsNorm输入侧通过Reshape调整gamma的shape。

- 归约算子约束：
  - 归约轴必须为INT32或INT64类型的标量或一维常量，keep\_dims必须为true。从最前一个归约轴到末轴，只允许跳过大小为1的维度。轴列表为空时，仅支持显式设置noop\_with\_empty\_axes为false，此时归约全部维度。
  - ReduceMean允许最前一个归约轴之前的维度为动态维度，归约结果直接连接加epsilon的Add。任一归约维度为动态维度时，整段不融合。
  - ReduceSum要求x为静态shape，N为归约元素数。乘法缩放的常量须等于用FLOAT32计算的1/N；除法缩放的分母须精确等于N，且N可用FLOAT32精确表示。

- 平方和归一化算子约束：
  - 平方支持Square、两个输入相同的Mul或指数为2的Pow。
  - 除法支持Div和RealDiv。Div(1, RMS)的分子必须为常量1。
  - epsilon必须为Add的一个常量输入，数据格式为ND，shape为标量或各维大小均为1。数据类型支持FLOAT16、BFLOAT16和FLOAT32，取值必须为FLOAT32可精确表示的非负有限值，不支持FLOAT32正次正规值。
  - 加epsilon的Add、ReduceSum后乘1/N的Mul、乘rstd的Mul及最后乘gamma的Mul均匹配两种输入顺序。最终Mul还须满足下述混合低精度约束。除法顺序固定：ReduceSum的结果除以N，常量1除以RMS得到倒数，归一化时RMS作为分母。
  - 归一化后必须与gamma相乘，不支持省略gamma或改变乘法结合顺序。

- 数据类型和Cast算子约束：
  - 平方、归约和归一化的计算类型必须为FLOAT32。输入Cast可省略。平方和归一化可以共用该Cast，也可以分别使用输入相同、目标类型相同的Cast。不支持将rstd降精度后再用于归一化。
  - 乘gamma前降精度时，若x、降精度Cast的目标类型和gamma同为FLOAT16或同为BFLOAT16，融合后的RmsNorm使用该类型的x和gamma。融合后的y在乘gamma后舍入，可能与融合前的结果存在舍入差异。
  - 上述场景中，其他分支使用的输入升精度结果须保留。用于归一化的输入升精度Cast带有控制边或设置了流标签时，若GE提供融合检查接口，先检查包含该Cast的子图。如果检查未通过，且没有其他被外部使用的输入升精度Cast，可以将原Cast留在子图外，再次检查。第二次检查仍未通过时不融合。
  - 场景一、二中，若平方和归一化共用同一低精度输入，Pow的指数2为FLOAT32常量，且平方、归一化和y的类型均为FLOAT32，则融合后将该输入乘以同类型的常量1，再转为FLOAT32。
  - 原图乘gamma的结果为FLOAT32时，RmsNorm使用FLOAT32输入，低精度gamma在输入侧升为FLOAT32。原有的输出类型转换Cast位于本规则的融合范围外。
  - 除法归一化后降精度时，若gamma为最终Mul的第一个输入，且gamma和归一化结果一个为FLOAT16、另一个为BFLOAT16，不支持融合。

- 输出约束：
  - RmsNorm的输出0（y）和输出1（rstd）均为必选。y与输入x的数据类型相同，rstd为FLOAT32。原图仅输出y时，输出1无需接出。
  - 原图同时输出rstd时，rstd在融合子图外只能连接NetOutput。内部统计量被其他计算分支复用时不支持融合。
  - 乘gamma的结果直接或经过一个或多个Cast后连接Add、AddV2或Adds时，不支持融合。

## 支持的型号

<!-- npu="960" id1 -->
<term>Ascend 960DT系列产品</term>
<!-- end id1 -->

<!-- npu="950" id2 -->
<term>Ascend 950PR&950DT系列产品</term>
<!-- end id2 -->
