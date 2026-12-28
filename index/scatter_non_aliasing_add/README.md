# ScatterNonAliasingAdd

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                     |     √    |
| <term>Ascend 950PR&950DT系列产品</term>                     |     √    |
| <term>Atlas A3系列产品</term>   |    √     |
| <term>Atlas A2系列产品</term>    |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                               |    ×     |
| <term>Atlas训练系列产品</term>                               |    ×     |

## 功能说明

- 算子功能：ScatterNonAliasingAdd执行"先拷贝、后散射累加"操作。将输入tensor x全量拷贝到输出y，然后根据indices指定的多维索引位置，将updates中的值累加到y的对应位置。输出y与输入x不共享内存（Non-Aliasing）。

- 计算公式：

$$
y = \text{copy}(x)
$$
$$
y[\text{indices}[i]] \mathrel{+}= \text{updates}[i], \quad i = 0, 1, \ldots, N-1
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
      <td>x</td>
      <td>输入</td>
      <td>源tensor，输出为其拷贝后散射累加updates。</td>
      <td>FLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>多维索引tensor，rank(indices) ≥ 1，shape[-1] = K ≤ rank(x)，指定散射目标位置。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>updates</td>
      <td>输入</td>
      <td>待累加的更新值tensor，shape = indices.shape[:-1] + x.shape[K:]，dtype必须与x相同。</td>
      <td>FLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出tensor，shape = x.shape，dtype = x.dtype。</td>
      <td>FLOAT16、FLOAT、INT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 输出y与输入x不共享内存（Non-Aliasing），y是独立分配的tensor。
- 所有输入输出均为FORMAT_ND（连续存储），不支持非连续tensor。
- indices的rank必须大于等于1且不超过8，最后一维表示索引深度K。rank > 8的indices会被CANN平台动态编译wrapper的RANK_LIMIT=8前置校验以E80012拒绝。
- x的rank不超过8（实现按MAX_STRIDES=8保存strides）。
- updates与x的dtype必须相同。
- updates的形状必须等于`indices.shape[:-1] + x.shape[K:]`；当该结果为标量时，updates可为标量形状`()`或形状为`(1,)`的单元素tensor。
- 支持空tensor：当x包含0维（x元素数为0）时，输出y为同shape的空tensor；当`indices.shape[:-1]`中存在0（散射条数N=0）时，输出y为x的完整拷贝。
- 重复索引按indices原始顺序多次累加；当afterAxis=1且散射行数N较大时启用SIMT原子累加路径，浮点累加顺序可能变化，其余路径结果确定性。
- indices中每个索引值必须满足0 ≤ index < x.shape[dim]，不支持负索引和越界索引。算子不对索引做合法性校验，调用方需保证索引合法，否则结果未定义。
- 支持静态shape、动态shape和动态Rank：图编译期以-1表示未知维度、-2表示未知rank，输出y继承x的shape与rank；执行期解析为具体维度后再按上述约束校验。
- 不满足上述dtype、format、rank、K及shape约束时，算子在构图、编译或tiling阶段返回失败，不进入kernel执行；具体错误码取决于拒绝发生的阶段。

## 实现说明

- 主路径采用SIMD实现（DMA数据搬运 + 向量寄存器计算，`op_kernel/arch35/scatter_non_aliasing_add_simd.h`）：按目标slot区间将工作分配给各核，每核独占目标区间内元素、无跨核竞争，按indices原始行序完成散射累加。FLOAT16在片上UB的fp32槽位中累加，回写时一次性舍入为fp16，SIMD路径不使用GM workspace；FLOAT/INT32直接在输出上累加。
- 保留SIMT实现作为托底路径（`op_kernel/arch35/scatter_non_aliasing_add_simt.h`）：当需要64位偏移（总元素数、每核元素数、散射条数N、每行更新元素数，或N×K、N×每行更新元素数超出INT32范围）或平台UB容量小于160KB时，tiling自动切换为SIMT执行。
- 当afterAxis≤64且散射行数N≥65536时，采用SIMT原子累加路径（按update行分核的asc_atomic_add），避免海量小行逐行DMA与同步开销：FLOAT/INT32直接在输出上原子累加；FLOAT16在GM fp32 workspace上原子累加（需要额外workspace，总元素数不超过256M时启用），末尾统一一次舍入回写fp16，避免fp16中间溢出导致NaN/Inf与golden语义不一致。

## 调用说明

本算子不提供aclnn单算子接口，仅支持GE图模式调用。

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式 | [test_geir_scatter_non_aliasing_add](examples/arch35/test_geir_scatter_non_aliasing_add.cpp) | 通过[算子IR](op_graph/scatter_non_aliasing_add_proto.h)构图方式调用ScatterNonAliasingAdd算子。 |

样例输入：`x`为`[3, 2]` FLOAT32（元素全为1），`indices`为`[2, 1]` INT32（值为`[[0], [2]]`），`updates`为`[2, 2]` FLOAT32（元素全为1），输出`y`为`[3, 2]` FLOAT32（值为`[[2, 2], [1, 1], [2, 2]]`）。在仓库根目录执行`bash build.sh --run_example scatter_non_aliasing_add graph --soc=ascend950`可编译并运行该样例。
