# InplaceApplyAdagrad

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

- 算子功能：InplaceApplyAdagrad实现自适应梯度算法的核心更新操作，主要用于在优化器中原地更新模型参数。accum/var以inplace语义执行，输出与对应输入共享Device内存，调用后输入被覆盖更新。

- 算子状态：算子IR定义（[inplace_apply_adagrad_proto.h](./op_graph/inplace_apply_adagrad_proto.h)）基于`ApplyAdagradD`接口适配而来，仅修改算子名称为`InplaceApplyAdagrad`，计算语义与`ApplyAdagradD`保持一致。

计算公式：

$$
\begin{aligned}
accum &+= grad \times grad \quad (\text{if update\_slots=true})\\
var &= var - lr \times grad \times (1 / \sqrt{accum})
\end{aligned}
$$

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
      <td>var</td>
      <td>输入</td>
      <td>可变张量。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>accum</td>
      <td>输入</td>
      <td>可变张量。与"var"具有相同类型。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lr</td>
      <td>输入</td>
      <td>学习率标量。与"var"具有相同类型。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad</td>
      <td>输入</td>
      <td>梯度张量。与"var"具有相同类型。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>var</td>
      <td>输出</td>
      <td>更新后的var张量。输出语义见"约束说明"。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>accum</td>
      <td>输出</td>
      <td>更新后的accum张量。输出语义见"约束说明"。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>update_slots</td>
      <td>属性</td>
      <td>布尔值，默认为true。如果为true，则更新accum张量；否则accum输出等于accum输入。</td>
      <td>Bool</td>
      <td>-</td>
    </tr>
    <tr>
      <td>use_locking</td>
      <td>属性</td>
      <td>布尔值，默认为false。如果为true，则使用锁保护var和accum张量的更新；否则行为未定义，但可能减少竞争。</td>
      <td>Bool</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- **形状约束**：输入张量var、accum和grad必须具有完全相同的形状和数据类型；输入张量lr必须为标量，即元素数为1的张量（如shape为[]或[1]）。
- **Rank约束**：支持标量（Rank为0）和多维张量（如Rank为9的张量）。含零长度维的输入保持原形状，两个输出均为空张量。
- **动态Shape/Rank**：算子声明支持动态Shape（未知维以-1表示）与动态Rank（以-2表示，此时shape按输入var推导），图执行前形状须已具体化。
- **格式约束**：全部张量均为ND格式；输入必须为连续存储张量，非连续输入需要调用方先行连续化。
- **原地更新语义**：GE图执行时输出var/accum与对应输入复用Device内存（in-place更新），输入原值在调用后不保留；accum被更新当且仅当update_slots=true，update_slots=false时accum输出等于accum输入，var始终基于更新后的accum计算。
- **数值行为**：FLOAT16/BFLOAT16输入在内部以FLOAT32累加与除法计算后按原类型回写（舍入到最近偶数）；NaN/Inf输入按IEEE语义传播；accum=0且grad≠0时结果为±Inf，accum=0且grad=0时结果为NaN。
- **异常拒绝场景**：lr非标量、各张量dtype不一致或var dtype不在FLOAT16/BFLOAT16/FLOAT32范围内时，算子在Tiling/编译阶段拒绝并报错。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| GE图模式 | [test_geir_inplace_apply_adagrad.cpp](examples/test_geir_inplace_apply_adagrad.cpp)  | 通过[算子IR](op_graph/inplace_apply_adagrad_proto.h)构图方式调用InplaceApplyAdagrad算子。         |

样例运行方式（需已安装CANN开发环境）：

```bash
bash build.sh --run_example inplace_apply_adagrad graph --soc=ascend950
```

样例使用固定的输入形状与全1输入数据进行功能演示（var/accum/grad形状为{2, 3}，lr为标量，dtype默认bfloat16，可在样例源码中修改），不含精度验证，仅验证构图与图执行链路是否连通；精度验证请使用`tests/st`下的ST用例。

## 适用场景

- InplaceApplyAdagrad适用于稀疏梯度场景，特别是在自然语言处理和推荐系统中。
- Adagrad优化器会为每个参数维护独立的学习率，适合处理稀疏数据。
- 由于累积平方梯度持续增长，学习率会单调递减，因此不适合长时间训练的场景。

## 精度与性能

- **精度**：算子支持FLOAT16、BFLOAT16和FLOAT32数据类型。在使用FLOAT16/BFLOAT16时，内部计算使用FLOAT32进行累加和除法运算以保持精度，最后再转换回原始类型输出。
- **性能**：算子基于AscendC ElementwiseSch调度框架实现，支持自动tiling和向量化计算，可充分利用NPU算力。实际性能取决于张量大小、数据类型和硬件平台。
