# ScatterNdAdd

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                          |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                          |    √     |
| <term>Atlas A3系列产品</term>    |    ×     |
| <term>Atlas A2系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：按indices指定的位置，将updates中的值加到var上，并原地更新var，与TensorFlow的ScatterNdAdd算子功能兼容。
- 计算公式：

  $$
  \text{output}[\text{indices}[j]] = \text{var}[\text{indices}[j]] + \text{updates}[j]
  $$

  - var是维度数量为P的张量。
  - indices是维度数量为Q的整型张量，shape为[d_0, ..., d_{Q-2}, K]，其中0 < K <= P。K是indices最后一维的长度，表示一次索引对应var的前K维。
  - updates是维度数量为Q-1+P-K的张量，shape为[d_0, ..., d_{Q-2}, var.shape[K], ..., var.shape[P-1]]。
  - j遍历indices的前Q-1维。多条索引指向var的同一个位置时，updates在该位置上累加。
  - 示例：

    输入var为：

    &emsp;&emsp;[[1, 2],

    &emsp;&emsp;&nbsp;[3, 4],

    &emsp;&emsp;&nbsp;[5, 6]]

    indices为[[1], [2], [1]]，updates为：

    &emsp;&emsp;[[10, 11],

    &emsp;&emsp;&nbsp;[20, 21],

    &emsp;&emsp;&nbsp;[30, 31]]

    算子的计算结果为：

    &emsp;&emsp;[[1, 2],

    &emsp;&emsp;&nbsp;[43, 46],

    &emsp;&emsp;&nbsp;[25, 27]]

    indices的最后一维长度为1，表示按var的第0维索引。indices中有两条索引都指向var的第1行，对应的updates在该行上累加。
  - 说明：

    - indices或updates为空Tensor时，不进行更新，输出与输入var相同。
    - var的数据类型为BOOL时，按取最大值的方式更新，等价于逻辑或。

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
        <td>待更新的张量，对应计算公式中的var。维度数量需要不小于indices最后一维的长度。</td>
        <td>BOOL、COMPLEX128、COMPLEX64、DOUBLE、FLOAT、FLOAT16、INT8、UINT8、INT16、UINT16、INT32、UINT32、INT64、UINT64</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>indices</td>
        <td>输入</td>
        <td>索引张量，对应计算公式中的indices，指定updates更新到var的哪些位置。最后一维的长度K表示一次索引对应var的前K维。</td>
        <td>INT64、INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>updates</td>
        <td>输入</td>
        <td>更新值张量，对应计算公式中的updates，加到var中indices指定的位置上。shape为indices.shape[:-1]与var.shape[K:]的拼接。</td>
        <td>BOOL、COMPLEX128、COMPLEX64、DOUBLE、FLOAT、FLOAT16、INT8、UINT8、INT16、UINT16、INT32、UINT32、INT64、UINT64</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>var</td>
        <td>输出</td>
        <td>更新后的张量，与输入var的shape和数据类型一致。</td>
        <td>BOOL、COMPLEX128、COMPLEX64、DOUBLE、FLOAT、FLOAT16、INT8、UINT8、INT16、UINT16、INT32、UINT32、INT64、UINT64</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>use_locking</td>
        <td>属性</td>
        <td>是否使用锁保护更新操作，默认值为false。tiling和kernel代码未读取该属性，取值不影响计算结果。</td>
        <td>BOOL</td>
        <td>-</td>
      </tr>
    </tbody></table>

## 约束说明

- AI Core实现要求var不能为空Tensor（元素个数必须大于0）；AI CPU实现允许空var（当被索引维长度为0且indices为空时返回成功，若indices非空则返回越界错误；当非索引尾维长度为0时，校验indices合法后返回成功）。
- indices最后一维的长度K的取值范围为[1, 8]；AI Core实现当前支持K∈[1, 7]，AI CPU实现支持K∈[1, 8]且K不大于var的维度数量。
- var的维度数量必须不小于indices最后一维的长度K。
- var、updates与输出var的数据类型必须一致。
- indices换算到var前K维上的位置超出范围时，AI CPU实现返回错误；AI Core实现启用support_out_of_bound_index模式时，该条索引对应的updates不参与计算。
- INT8、UINT8、INT16、UINT16、UINT32、UINT64、DOUBLE、COMPLEX64、COMPLEX128数据类型仅由AI CPU实现支持。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| 图模式调用 | [test_geir_scatter_nd_add](./examples/test_geir_scatter_nd_add.cpp) | 通过[算子IR](./op_graph/scatter_nd_add_proto.h)构图方式调用ScatterNdAdd算子。 |
