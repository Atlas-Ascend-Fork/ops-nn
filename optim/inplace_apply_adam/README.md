# InplaceApplyAdam

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 960PR系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     ×    |
|  <term>Atlas A2系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：根据Adam算法原地更新变量"var"。计算逻辑与ApplyAdam相同，额外输出更新后的m和v；但var/m/v以inplace语义执行，输出与对应输入共享Device内存，调用后输入被覆盖更新，无需额外的赋值拷贝。

- 算子状态：算子IR定义（[inplace_apply_adam_proto.h](./op_graph/inplace_apply_adam_proto.h)）基于`ApplyAdamD`接口适配而来，仅修改算子名称为`InplaceApplyAdam`，计算语义与`ApplyAdamD`保持一致。

- 计算公式：

  $$
  lr\_t = lr \times \frac{\sqrt{1 - beta2\_power}}{1 - beta1\_power}
  $$

  $$
  m = m + (1 - beta1) \times (grad - m)
  $$

  $$
  v = v + (1 - beta2) \times (grad \times grad - v)
  $$

  - 若use_nesterov = True:

    $$
    var = var - lr\_t \times \frac{m \times beta1 + (1 - beta1) \times grad}{\epsilon + \sqrt{v}}
    $$

  - 若use_nesterov = False:

    $$
    var = var - lr\_t \times \frac{m}{\epsilon + \sqrt{v}}
    $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
<col style="width: 100px">
<col style="width: 150px">
<col style="width: 280px">
<col style="width: 330px">
<col style="width: 120px">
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
    <td>var</td>
    <td>输入</td>
    <td>待更新的参数张量，应来自Variable。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>m</td>
    <td>输入</td>
    <td>一阶矩估计，应来自Variable。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>v</td>
    <td>输入</td>
    <td>二阶矩估计，应来自Variable。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta1_power</td>
    <td>输入</td>
    <td>beta1的幂次，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta2_power</td>
    <td>输入</td>
    <td>beta2的幂次，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>lr</td>
    <td>输入</td>
    <td>学习率，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta1</td>
    <td>输入</td>
    <td>一阶矩估计的衰减率，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta2</td>
    <td>输入</td>
    <td>二阶矩估计的衰减率，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>epsilon</td>
    <td>输入</td>
    <td>用于数值稳定性的小常数，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>grad</td>
    <td>输入</td>
    <td>梯度张量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>use_locking</td>
    <td>属性</td>
    <td>是否在更新时加锁，默认为False。当前实现不强制互斥锁，仅作语义占位。</td>
    <td>Bool</td>
    <td>-</td>
    </tr>
    <tr>
    <td>use_nesterov</td>
    <td>属性</td>
    <td>是否使用Nesterov加速梯度，默认为False。</td>
    <td>Bool</td>
    <td>-</td>
    </tr>
    <tr>
    <td>var</td>
    <td>输出</td>
    <td>更新后的参数张量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>m</td>
    <td>输出</td>
    <td>更新后的一阶矩估计。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>v</td>
    <td>输出</td>
    <td>更新后的二阶矩估计。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
</tbody></table>

## 约束说明

- var、m、v、grad输入张量必须具有相同的形状，支持动态Shape（维值未知以-1表示）与动态Rank（rank未知以-2表示）；除形状需一致外，对rank及每维取值无额外约束。
- beta1_power、beta2_power、lr、beta1、beta2、epsilon为标量输入（标量或shape大小为1的张量）。
- 全部输入与输出的数据类型必须与var一致。
- var、m、v、grad仅支持ND格式的连续Tensor。
- 不支持空Tensor（任一输入张量的元素个数为0）。
- 输出var/m/v与对应输入共享Device内存（inplace语义），调用后输入var/m/v被更新为输出值。
- FP16/BF16输入升精度至FP32计算，输出按舍入方式（RINT）写回原数据类型。
- beta1_power=1时（1-beta1_power）为0，除法按IEEE 754浮点标准产生Inf/NaN；v为负时sqrt(v)产生NaN；NaN/Inf输入按浮点运算规则传播。
- 违反上述约束的输入（dtype不一致、标量参数非标量、形状不一致等）在Tiling阶段被拒绝，图执行失败并输出对应错误日志。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| GE图模式 | [test_geir_inplace_apply_adam](./examples/test_geir_inplace_apply_adam.cpp) | 通过[算子IR](./op_graph/inplace_apply_adam_proto.h)构图方式调用InplaceApplyAdam算子。样例经`bash build.sh --run_example inplace_apply_adam graph`编译并执行，运行无需传入参数。 |
