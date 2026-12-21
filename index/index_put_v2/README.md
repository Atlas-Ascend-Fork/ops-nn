# IndexPutV2

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                          |    √    |
| <term>Ascend 950PR&950DT系列产品</term>                          |    √    |
| <term>Atlas A3系列产品</term>    |    ×     |
| <term>Atlas A2系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×   |

## 功能说明

`IndexPutV2`根据`indexed_sizes`选择索引轴，用`indices`定位要更新的元素，将`value`中的对应值原地写入或累加到`x`。未选中的元素保持不变。

设$p$为选中的位置，$v$为`value`中对应的更新值。

- `accumulate=false`时，执行$x[p] = v$。
- `accumulate=true`时，对数值类型执行$x[p] = x[p] + v$，对BOOL类型执行逻辑或$x[p] = x[p] \vee v$。

## 参数说明

<table style="table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 150px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 300px">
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
        <td>必选输入</td>
        <td>待更新的张量。</td>
        <td>INT64、INT32、FLOAT、FLOAT16、BFLOAT16、INT8、UINT8、BOOL</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>value</td>
        <td>必选输入</td>
        <td>更新值，数据类型与输入<code>x</code>相同。</td>
        <td>INT64、INT32、FLOAT、FLOAT16、BFLOAT16、INT8、UINT8、BOOL</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>indexed_sizes</td>
        <td>必选输入</td>
        <td>一维索引轴掩码。每个元素为0或1，按<code>x</code>的轴顺序排列。</td>
        <td>INT64</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>indexed_strides</td>
        <td>必选输入</td>
        <td>与<code>indexed_sizes</code>同形状的一维步长张量，步长以元素为单位。</td>
        <td>INT64</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>indices</td>
        <td>动态输入</td>
        <td>索引张量列表。列表中所有张量使用同一数据类型。</td>
        <td>INT64、INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>x</td>
        <td>必选输出</td>
        <td>原地更新后的<code>x</code>，与输入<code>x</code>的形状、数据类型和存储空间相同。</td>
        <td>INT64、INT32、FLOAT、FLOAT16、BFLOAT16、INT8、UINT8、BOOL</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>accumulate</td>
        <td>可选属性</td>
        <td>默认值为<code>false</code>，表示替换。设为<code>true</code>时累加。</td>
        <td>BOOL</td>
        <td>-</td>
      </tr>
    </tbody></table>

## 约束说明

### 索引轴与索引值

- `x`最多为8维。`indexed_sizes`的长度不能超过`x`的维数。掩码须至少包含一个`1`，且Tiling时可读取掩码的值。
- `indexed_sizes`中的`1`表示使用一个索引张量，`0`表示保留该轴。`indices`中的张量个数必须等于`1`的个数，并按索引轴的先后顺序排列。保留轴无需占位张量。末尾省略的轴按保留轴处理，建议显式填入`0`。
- 对长度为`D`的索引轴，索引值必须在`[-D, D)`范围内。负索引加上`D`后参与寻址，例如`-1`表示该轴的最后一个位置。调用前需确保索引未越界。

### 索引和更新值的形状

- GEIR和Kernel通路不支持`x`（self）、`value`或任一索引张量为空，也不支持`indices`列表为空。
- 调用前须将`indices`中的各索引张量广播到相同的形状`B`，并将`value`展开到完整的选中区域形状。
  - 索引轴连续时，在`x`的形状中用`B`替换这些轴，其余轴保持原位。
  - 索引轴不连续时，将`B`放在最前面，再按原顺序排列所有保留轴。

以`x.shape=(3, 4, 5)`为例，下表给出调用时应传入的形状。

| `indexed_sizes` | 索引表示 | 每个索引张量的形状 | `value`的形状 |
| --- | --- | --- | --- |
| `[0, 1, 0]` | `x[:, i, :]` | `(2,)` | `(3, 2, 5)` |
| `[1, 0, 1]` | `x[i, :, j]` | `(2, 3)` | `(2, 3, 4)` |

第二行中，如果`i`和`j`的原始形状分别为`(2, 1)`和`(1, 3)`，调用前应将两者都展开到`(2, 3)`。

### 更新行为与存储布局

- INT8和UINT8仅支持`accumulate=false`。
- 多个索引指向同一位置时，替换操作不保证写入顺序。累加操作会计入该位置的所有更新值，浮点累加顺序可能影响舍入结果。
- 当前实现根据`x`的形状或视图步长计算地址，`indexed_strides`不能覆盖实际步长。视图的存储偏移须非负，步长与逻辑形状逐轴对应。
- 使用非连续的`x`、`value`或索引张量时，`x`和每个索引张量均须为1至4维。不满足此限制时，需先将输入转为连续张量。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_index_put_v2](examples/arch35/test_aclnn_index_put_v2.cpp) | 通过[aclnnIndexPutImpl](./docs/aclnnIndexPutImpl.md)接口方式调用IndexPutV2算子。 |
| GEIR调用 | [IndexPutV2 950示例](./examples/test_geir_index_put_v2.cpp) | 在Ascend 950PR&950DT系列产品上构图并运行IndexPutV2算子。原型见[IndexPutV2 REG_OP](op_graph/index_put_v2_proto.h)。在仓库根目录执行`bash build.sh --run_example index_put_v2 graph --soc=ascend950`可编译并运行该样例。 |
