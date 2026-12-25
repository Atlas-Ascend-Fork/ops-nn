# MatmulV3 FP32 Precision Configuration

## Default Precision Behavior of the MatmulV3 Operator

When the left and right matrix inputs of the `matmulv3` operator meet the `2d/fp32/nd` condition and `hf32` is not enabled, the `fp32 vector` high-precision mode is enabled by default. This mode delivers higher precision (compared with the `fp32 cube` high-performance mode), but the performance may be degraded. To enable the `fp32 cube` high-performance mode of the `matmulv3` operator, select the corresponding switching method based on the path.

## aclnn Single Operator

Set parameter `cubeMathType` in the `aclnnMatmulGetWorkspaceSize` API to 0 (corresponding to the enumeration value `KEEP_DTYPE`) to switch the precision mode to the `fp32 cube` high-performance mode.

## torch Single Operator/Graph

Configure the following switch in the operator script to switch to the `fp32 cube` high-performance mode.<br>
```python
torch_npu.npu.matmul.cube_math_type = torch_npu.npu.CubeMathType.KEEP_DTYPE
```

## geir Graph

### Enabling the fp32 Cube High-Performance Mode for Matmul/MatmulV2

Create the `op_impl_mode.ini` file and add the configuration for reading `op_impl_mode.ini` in the script to switch from the `fp32 vector` high-precision mode to the `fp32 cube` high-performance mode.<br>
`op_impl_mode.ini`
```bash
[ByOpType]
MatMul=high_performance
MatMulV2=high_performance
```

```c++
ge_ini_options[ge::AscendString("ge.exc.op_precision_mode")] = ge::AscendString("./op_impl_mode.ini")
```

### Enabling the fp32 Cube High-Performance Mode for MatmulV3

Set the operator attribute `opImplMode` to 0x2 in the geir API of the `MatmulV3` operator.
```c++
ge::op::MatMulV3 op("mmv3");
// ... set_input_x1/x2/bias/offset_w ...
op.set_attr_transpose_x1(false);
op.set_attr_transpose_x2(false);
op.set_attr_offset_x(0);
op.SetAttr("opImplMode", static_cast<int64_t>(0x2));   // or op.set_attr_opImplMode(2)
```

## tf Graph

Create the `op_impl_mode.ini` file and add the configuration for reading `op_impl_mode.ini` in the script to switch from the `fp32 vector` high-precision mode to the `fp32 cube` high-performance mode.<br>
`op_impl_mode.ini`
```bash
[ByOpType]
MatMul=high_performance
MatMulV2=high_performance
```

```c++
cust_op.parameter_map["op_precision_mode"].s = tf.compat.as_bytes("./op_impl_mode.ini")
```

## atc/onnx Graph

Create the `op_impl_mode.ini` file and add the parameter for reading the path of `op_impl_mode.ini` to switch from the `fp32 vector` high-precision mode to the `fp32 cube` high-performance mode.<br>
`op_impl_mode.ini`
```bash
[ByOpType]
MatMul=high_performance
MatMulV2=high_performance
```
```bash
atc --op_impl_mode=./op_impl_mode.ini
```

## Applicable Products

<!-- npu="960" id2 -->
Ascend 960DT products
<!-- end id2 -->

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->
