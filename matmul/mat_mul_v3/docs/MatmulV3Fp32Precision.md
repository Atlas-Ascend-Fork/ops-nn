# MatmulV3 FP32精度配置

## MatmulV3算子精度默认行为

`matmulv3`算子左、右矩阵输入满足`2d/fp32/nd`且未开启`hf32`条件，则默认开启`fp32 vector`高精度，此模式下精度更高(相较于`fp32 cube`高性能模式)，但性能可能会降低，如需开启`matmulv3`算子`fp32 cube`高性能模式，不同的通路选择对应的切换方式即可。

## aclnn单算子
将`aclnnMatmulGetWorkspaceSize`接口中参数`cubeMathType`设置为0(对应枚举值`KEEP_DTYPE`)，可切换精度模式为`fp32 cube`高性能模式

## torch单算子/图
在算子脚本中配置以下开关切换至`fp32 cube`高性能模式<br>
```python
torch_npu.npu.matmul.cube_math_type = torch_npu.npu.CubeMathType.KEEP_DTYPE
```

## geir图
### Matmul/MatmulV2开启fp32 cube高性能模式
创建`op_impl_mode.ini`文件，在脚本中添加读取`op_impl_mode.ini`配置，实现从`fp32 vector`高精度模式切换至`fp32 cube`高性能模式<br>
`op_impl_mode.ini`
```bash
[ByOpType]
MatMul=high_performance
MatMulV2=high_performance
```

```c++
ge_ini_options[ge::AscendString("ge.exc.op_precision_mode")] = ge::AscendString("./op_impl_mode.ini")
```

### MatmulV3开启fp32 cube高性能模式
在`MatmulV3`算子的geir接口中设置算子属性`opImplMode`为0x2
```c++
ge::op::MatMulV3 op("mmv3");
// ... set_input_x1/x2/bias/offset_w ...
op.set_attr_transpose_x1(false);
op.set_attr_transpose_x2(false);
op.set_attr_offset_x(0);
op.SetAttr("opImplMode", static_cast<int64_t>(0x2));   // 或op.set_attr_opImplMode(2)
```

## tf图
创建`op_impl_mode.ini`文件，在脚本中添加读取`op_impl_mode.ini`配置，实现从`fp32 vector`高精度模式切换至`fp32 cube`高性能模式<br>
`op_impl_mode.ini`
```bash
[ByOpType]
MatMul=high_performance
MatMulV2=high_performance
```

```c++
cust_op.parameter_map["op_precision_mode"].s = tf.compat.as_bytes("./op_impl_mode.ini")
```

## atc/onnx图
创建`op_impl_mode.ini`文件，添加参数读取`op_impl_mode.ini`的路径，实现从`fp32 vector`高精度模式切换至`fp32 cube`高性能模式<br>
`op_impl_mode.ini`
```bash
[ByOpType]
MatMul=high_performance
MatMulV2=high_performance
```
```bash
atc --op_impl_mode=./op_impl_mode.ini
```

## 支持的型号

<!-- npu="960" id2 -->
Ascend 960DT系列产品
<!-- end id2 -->

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->
