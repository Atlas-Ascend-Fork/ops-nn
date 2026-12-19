# ScatterAddWithSorted

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                          |    √  |
| <term>Ascend 950PR&950DT系列产品</term>                          |    √  |
| <term>Atlas A3系列产品</term>    |    √    |
| <term>Atlas A2系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×   |
|  <term>Kirin X90处理器系列产品</term> | √ |
|  <term>Kirin 9030处理器系列产品</term> | √ |

## 功能说明

- 算子功能：scatter_add（沿第0维累加）的确定性实现路径，Ascend 950PR&950DT系列产品开启确定性计算后由aclnnScatterAdd在内部调用。将value中的各行按sorted_index给出的行号逐个累加到var的对应行上，var同时作为输入和输出。
- 在计算时需要满足以下要求：
  - var与value的数据类型一致。
  - sorted_index、pos的数据类型为INT32或INT64。
  - pos为可选输入，元素个数需要与sorted_index相同。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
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
      <td>var</td>
      <td>输入</td>
      <td>待更新的目标张量，Device侧的aclTensor。</td>
      <td>FLOAT16、FLOAT32、INT32、BFLOAT16、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value</td>
      <td>输入</td>
      <td>待累加的值，Device侧的aclTensor，shape与sorted_index对应，数据类型与var一致。</td>
      <td>FLOAT16、FLOAT32、INT32、BFLOAT16、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>sorted_index</td>
      <td>输入</td>
      <td>升序排列后的行索引（线性索引），Device侧的aclTensor。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>pos</td>
      <td>输入</td>
      <td>可选输入，sorted_index中各元素排序前的位置下标，元素个数与sorted_index相同，Device侧的aclTensor。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>var</td>
      <td>输出</td>
      <td>更新后的张量，与输入var为同一块内存。</td>
      <td>FLOAT16、FLOAT32、INT32、BFLOAT16、INT8、UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：var、value不支持INT8、UINT8。
- Kirin X90/Kirin 9030处理器系列产品：不支持BFLOAT16。

## 约束说明

无

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| PyTorch API | [test_torch_scatter_add_with_sorted.py](examples/test_torch_scatter_add_with_sorted.py) | 通过`torch.Tensor.scatter_add_`接口调用，PyTorch框架在内部把该场景路由到ScatterAddWithSorted算子。 |
