# DynamicMxQuant

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    ×     |
| <term>Atlas A2系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：在给定的轴axis上，根据每blocksize个数，计算出这组数对应的量化尺度mxscale，然后对这组数每一个除以mxscale，根据round_mode转换到对应的dst_type，得到量化结果y。根据scale_alg的取值，采用不同的算法进行量化。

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
      <td>待量化数据。FLOAT输入仅支持blocksize=32，且量化轴维度不小于32；scale_alg=3仅支持FLOAT16或BFLOAT16。</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>输入</td>
      <td>量化发生的轴</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>round_mode</td>
      <td>可选属性</td>
      <td>数据转换的模式</td>
      <td>STRING</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dst_type</td>
      <td>输入</td>
      <td>指定数据转换后y的类型</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>blocksize</td>
      <td>输入</td>
      <td>每次量化的元素个数</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale_alg</td>
      <td>输入</td>
      <td>mxscale的计算方法</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dst_type_max</td>
      <td>可选属性</td>
      <td>量化计算时使用的目标类型上限，默认值为0.0。支持0.0或6.0～12.0。dst_type_max仅在scale_alg=2时生效；当scale_alg为0、1或3时，dst_type_max必须为0.0。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>max_low_bound</td>
      <td>可选属性</td>
      <td>量化计算时使用的最大绝对值下界，默认值为0.0。scale_alg=1或3时取值必须有限且非负；scale_alg=0或2时必须为0.0。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输入x量化后的对应结果</td>
      <td>FLOAT4_E2M1、FLOAT4_E1M2、FLOAT8_E4M3FN、FLOAT8_E5M2</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mxscale</td>
      <td>输出</td>
      <td>每个分组共享的scale</td>
      <td>FLOAT8_E8M0（scale_alg=0/1/2）；FLOAT8_E4M3FN（scale_alg=3）</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 关于x、mxscale的shape约束说明如下：
  - rank(mxscale) = rank(x) + 1。
  - axis_change = axis if axis >= 0 else axis + rank(x)。
  - mxscale.shape[axis_change] = (ceil(x.shape[axis] / blocksize) + 2 - 1) / 2。
  - mxscale.shape[-1] = 2。
  - 其他维度与输入x一致。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn V1调用 | [test_aclnn_dynamic_mx_quant](./examples/arch35/test_aclnn_dynamic_mx_quant.cpp) | 通过[aclnnDynamicMxQuant](./docs/aclnnDynamicMxQuant.md)接口调用，支持scale_alg=0/1。 |
| aclnn V2调用 | [test_aclnn_dynamic_mx_quant_v2](./examples/arch35/test_aclnn_dynamic_mx_quant_v2.cpp) | 通过[aclnnDynamicMxQuantV2](./docs/aclnnDynamicMxQuantV2.md)接口调用，支持scale_alg=0/1/2。 |
| aclnn V3调用 | [test_aclnn_dynamic_mx_quant_v3](./examples/arch35/test_aclnn_dynamic_mx_quant_v3.cpp) | 通过[aclnnDynamicMxQuantV3](./docs/aclnnDynamicMxQuantV3.md)接口调用，支持scale_alg=0/1/2/3。 |
| 图模式 | [test_geir_dynamic_mx_quant](./examples/test_geir_dynamic_mx_quant.cpp) | 通过[算子IR](./op_graph/dynamic_mx_quant_proto.h)构图方式调用DynamicMxQuant算子。 |
