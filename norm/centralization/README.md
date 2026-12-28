# Centralization

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | √ |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

对输入张量`x`，沿`axes`指定的轴计算均值，再从每个元素中减去对应的均值。

$$
y = x - \operatorname{mean}(x, \mathrm{axes})
$$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| `x` | 输入 | 待中心化的张量，至少有一个维度。 | FLOAT、FLOAT16 | ND |
| `y` | 输出 | 中心化结果，形状和数据类型与`x`相同。 | FLOAT、FLOAT16 | ND |
| `axes` | 可选属性 | 归约轴列表。每个轴的取值范围为`[-rank(x), rank(x))`，重复的轴只计算一次。GE图中省略此属性时，默认沿最后一个轴归约。 | LIST_INT | - |

显式传入`axes=[]`时，有限输入元素对应的输出为0，NaN或无穷输入元素对应的输出为NaN。

## 约束说明

- 在CANN 9.3.0中，<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>在线编译（JIT）最多接受8维输入。9维及以上输入请使用预编译算子。对于26维及以上输入，还需在建图时指定完整的输入形状。
- 执行26维及以上输入的静态图时，请先调用`CompileGraph`，再向`RunGraphWithStreamAsync`传入空的输出向量，让GE分配并返回完整形状的输出张量。同步接口`ge::Session::RunGraph`返回的张量描述只能保留前25个维度的长度。
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>支持空张量和动态图。执行时，输入张量的各维度必须已确定。在CANN 9.3.0中，若输入的秩到执行时才确定，则实际秩必须小于25。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| GE图模式 | [test_geir_centralization](examples/test_geir_centralization.cpp) | 使用`ge::op::Centralization`构图。 |
| TensorFlow图模式 | - | 使用自定义算子`Centralization`，将`axes`作为整数列表属性传入。 |
