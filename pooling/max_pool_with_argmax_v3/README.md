# MaxPoolWithArgmaxV3

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>                   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>                   |     √    |
|  <term>Atlas A3系列产品</term>  |     ×    |
|  <term>Atlas A2系列产品</term>   |     ×    |
|  <term>Atlas 200I/500 A2推理产品</term>                   |     ×    |
|  <term>Atlas推理系列产品</term>                           |     ×    |
|  <term>Atlas训练系列产品</term>                           |     ×    |

## 功能说明

- 算子功能：对于输入数据计算2维最大池化操作。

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
      <td>x</td>
      <td>输入</td>
      <td>输入的3D或4D张量。</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>ksize</td>
      <td>属性</td>
      <td>池化窗口的大小，长度为2，且数组元素必须都大于0。</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>属性</td>
      <td>滑动窗口的步长，长度为2，且数组元素必须都大于0。</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>pads</td>
      <td>属性</td>
      <td>每一条边补充的层数，长度为2，且数组元素需满足0 <= pads[i] <= ksize[i] / 2。</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>属性</td>
      <td>指定argmax输出的数据类型，支持int32(3)或int64(9)。默认int32(3)。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dilation</td>
      <td>属性</td>
      <td>控制窗口中元素的步幅，长度为2，且数组元素必须都大于0。默认{1, 1}。</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ceil_mode</td>
      <td>属性</td>
      <td>计算输出形状时取整的方法。为true时用向上取整的方法，为false时向下取整。默认false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>属性</td>
      <td>数据格式，支持"NCHW"或"NHWC"。默认"NCHW"。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>池化后的最大值张量，与输入x类型相同。</td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>argmax</td>
      <td>输出</td>
      <td>最大值对应的索引位置，shape与y相同。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- **值域限制说明：**
  - x：元素总数必须大于0；输入数据格式支持ND、NCHW、NHWC。
  - data_format：3D输入时NCHW按CHW处理，NHWC按HWC处理。
  - y和argmax的shape必须相同，且输出H、W维度必须大于0。
  - argmax为int32时，输入x的H*W-1不能超过INT32_MAX(2147483647)，否则需使用dtype=9(int64)。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_max_pool_with_argmax_v3](examples/arch35/test_aclnn_max_pool_with_argmax_v3.cpp) | 通过[aclnnMaxPool2dWithIndices](../max_pool3d_with_argmax_v2/docs/aclnnMaxPool2dWithIndices.md)接口方式调用MaxPoolWithArgmaxV3算子。 |
| GE图模式 | [test_geir_max_pool_with_argmax_v3](examples/arch35/test_geir_max_pool_with_argmax_v3.cpp) | 通过[算子IR](op_graph/max_pool_with_argmax_v3_proto.h)构图方式调用MaxPoolWithArgmaxV3算子。 |
