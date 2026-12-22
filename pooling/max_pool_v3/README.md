# MaxPoolV3

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|<term>Ascend 960DT系列产品</term>   |     √    |
|<term>Ascend 950PR&950DT系列产品</term>   |     √    |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                     |    ×     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                             |    √     |

## 功能说明

MaxPoolV3执行二维最大池化。GE算子接收四维输入，aclnnMaxPool接口支持三维或四维输入。

当`global_pooling=False`且`padding_mode="CALCULATED"`时，分别对高、宽应用下列公式。$L_{in}$ 和 $L_{out}$ 表示该方向的输入和输出大小，$k$ 和 $s$ 分别为ksize和strides中按data_format排列的对应分量。批次大小和通道数保持不变。

- 计算高度时，$(p_{start}, p_{end})$ 为上、下填充量，取pads的前两个元素。
- 计算宽度时，$(p_{start}, p_{end})$ 为左、右填充量，取pads的后两个元素。

$$
L_{out} = \begin{cases}
\left\lfloor\frac{L_{in} + p_{start} + p_{end} - k}{s}\right\rfloor + 1 & \text{if ceil\_mode is False} \\
\left\lceil\frac{L_{in} + p_{start} + p_{end} - k}{s}\right\rceil + 1 & \text{if ceil\_mode is True}
\end{cases}
$$

当`ceil_mode=True`且 $(L_{out}-1)s \ge L_{in}+p_{start}$ 时，最后一个窗口的起点落在末端填充区域或其外部，需将 $L_{out}$ 减1。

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
      <td>4维输入tensor。</td>
      <td>FLOAT16、BF16、FLOAT32、DOUBLE、INT32、INT64、UINT8、INT16、INT8、UINT16、QINT8</td>
      <td>ND、NHWC、NCHW</td>
    </tr>
    <tr>
      <td>ksize</td>
      <td>属性</td>
      <td>最大池化的窗口大小，长度为4的列表。N和C维度的ksize必须为1，H和W维度的ksize必须大于0。</td>
      <td>ListInt</td>
      <td>-</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>属性</td>
      <td>滑动窗口的步长，长度为4的列表。N和C维度的stride必须为1。</td>
      <td>ListInt</td>
      <td>-</td>
    </tr>
    <tr>
      <td>padding_mode</td>
      <td>属性</td>
      <td>指定padding的方式。支持"SAME"、"VALID"、"CALCULATED"，默认为"CALCULATED"。"SAME"时填充使输出shape等于ceil(input shape / stride)；"VALID"时不填充；"CALCULATED"时使用pads计算输出shape。</td>
      <td>String</td>
      <td>-</td>
    </tr>
    <tr>
      <td>pads</td>
      <td>属性</td>
      <td>沿着空间轴方向开始和结束的位置填充。长度为4，指定[top, bottom, left, right]的填充量。仅在padding_mode为"CALCULATED"时生效。默认值为{0,0,0,0}。</td>
      <td>ListInt</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>属性</td>
      <td>输入输出的数据格式，支持"NHWC"和"NCHW"，默认为"NCHW"。</td>
      <td>String</td>
      <td>-</td>
    </tr>
    <tr>
      <td>global_pooling</td>
      <td>属性</td>
      <td>是否使用全局池化。为True时忽略ksize和pads，输出H和W均为1。默认False。</td>
      <td>Bool</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ceil_mode</td>
      <td>属性</td>
      <td>计算输出形状的取整模式。True时向上取整，False时向下取整。padding_mode为"SAME"或"VALID"时仅支持False。默认False。</td>
      <td>Bool</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>4维输出tensor，与输入x具有相同的数据类型和格式。</td>
      <td>FLOAT16、BF16、FLOAT32、DOUBLE、INT32、INT64、UINT8、INT16、INT8、UINT16、QINT8</td>
      <td>ND、NHWC、NCHW</td>
    </tr>
  </tbody></table>

## 约束说明

在Ascend 950PR和950DT上，使用ND描述符时，维度顺序由`data_format`指定。该系列产品不支持DOUBLE和QINT8。

- **值域限制说明：**
  - ksize：长度为4的列表。H和W维度的ksize必须大于0，N和C维度的ksize必须为1。
  - strides：长度为4的列表。N和C维度的stride必须为1，H和W维度的stride必须大于0。
  - padding_mode：支持"SAME"、"VALID"、"CALCULATED"三种模式。
  - pads：长度为4，按[top, bottom, left, right]指定填充量，仅在padding_mode为"CALCULATED"时生效。各侧填充量应非负，且上、下之和不超过窗口高度，左、右之和不超过窗口宽度。窗口完全落在填充区域时，浮点类型输出负无穷，整数类型输出该类型的最小值。
  - global_pooling：为True时，输出H和W均为1，ksize和pads被忽略。
  - ceil_mode：padding_mode为"SAME"或"VALID"时仅支持False。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口 | [test_aclnn_max_pool](examples/test_aclnn_max_pool.cpp) | 通过[aclnnMaxPool](docs/aclnnMaxPool.md)接口方式调用MaxPoolV3算子。 |
| GE图模式 | [test_geir_max_pool_v3](examples/test_geir_max_pool_v3.cpp) | 通过[算子IR](op_graph/max_pool_v3_proto.h)构图调用MaxPoolV3算子。 |

GE算子的pads顺序为[上，下，左，右]，aclnnMaxPool接口的四元素pads顺序为[上，左，下，右]。

### 在Ascend 950PR和950DT上运行示例

使用`source`加载CANN安装目录下的`set_env.sh`，确认设备0可用后，在`pooling/max_pool_v3/examples`目录执行以下命令。

```bash
g++ -std=c++17 test_geir_max_pool_v3.cpp -I"$ASCEND_HOME_PATH/include" \
    -I"$ASCEND_OPP_PATH/built-in/op_proto/inc" -L"$ASCEND_HOME_PATH/lib64" \
    -lge_runner -lgraph -lgraph_base -o test_geir_max_pool_v3
./test_geir_max_pool_v3

g++ -std=c++17 test_aclnn_max_pool.cpp -I"$ASCEND_HOME_PATH/include" \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lnnopbase -lopapi_nn -o test_aclnn_max_pool
./test_aclnn_max_pool
```

GE示例对形状为[1, 1, 4, 4]的输入使用2 × 2窗口和步长2，校验输出形状和数值，成功时打印`MaxPoolV3 passed: 6 8 14 16`。aclnn示例采用向上取整模式，打印16个结果，前四个为5、6、8、9。
