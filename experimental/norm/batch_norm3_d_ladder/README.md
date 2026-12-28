# BatchNorm3DLadder

## 范围与来源

本贡献把团队已提交竞赛归档仓的 BatchNorm3D Host/Kernel 实现接入正式仓实验区，使用独立注册名 `BatchNorm3DLadder`，不覆盖现有同名算子。最终名称和分类以社区需求评审意见为准。

- 原贡献者：`Chenxiupang`；本次集成提交者：`dhltat`。
- 来源：[竞赛归档 PR #3122](https://gitcode.com/cann/cann-ops-competitions/pull/3122)。
- 仅使用用户指定的九月榜一 #520600；未读取或改动后续优化版本。需补充 FP16、近常数输入和多通道尾部的正式仓验证。
- 保留原 Host 调度和 Kernel 数值实现，仅调整注册符号、文件名、构建接入和交付文档；历史平台结果不能替代本次集成验证。

## 接口和计算

x 为 FP16/FP32 NCDHW；scale、offset 为 FP32 [C]；输出 y 同 x，save_mean、save_variance 为 FP32 [C]；epsilon 默认 1e-5。

每个通道在 N*D*H*W 上求均值与有偏方差，y=(x-mean)/sqrt(variance+epsilon)*scale+offset；save_variance 返回方差而非逆标准差。

目标配置为 `ascend910b`（Atlas A2）。本 PR 不提供自动生成的 aclnn 接口；示例通过 `aclopCompileAndExecute` 调用上述注册名。Host 根据元信息决定 tiling，张量计算在 Kernel 完成。

## 调度策略

按通道和归约长度选择驻留、分块、流水及小张量路径，复用通道统计量。

保留的尺寸分支用于历史性能调优，不代表对任意 shape、设备和输入值已经完成正式仓验证。请先跑精度，再比较相同 shape/dtype/设备的性能。

## 构建及测试

从仓库根目录使用项目标准构建入口：

```bash
bash build.sh --pkg --experimental --soc=ascend910b --ops=batch_norm3_d_ladder
bash build.sh --experimental --soc=ascend910b --ops=batch_norm3_d_ladder -u --ophost
```

安装构建出的自定义 OPP 包并设置其环境后，运行数值烟测（须 Ascend 910B 和 CANN 开发环境）：

```bash
cmake -S experimental/norm/batch_norm3_d_ladder/examples -B /tmp/batch_norm3_d_ladder-example
cmake --build /tmp/batch_norm3_d_ladder-example
/tmp/batch_norm3_d_ladder-example/test_aclop_batch_norm3_d_ladder 0
```

Host UT 调用实际注册的推导函数并核对输出形状；示例实际执行 Device 算子，将结果与独立 CPU 公式比较，不以启动成功代替数值通过。

## 验证状态

已完成原始快照文件摘要、注册名唯一性、相对 include 和改动范围检查。本地是 Windows，未执行 CANN 编译、Host UT 或 NPU 数值烟测；上述命令待具备环境后运行，官方 CI 状态以本 PR 最新提交为准。保留对原始算法的待验证项，不宣称已达到生产可用。
