# ConfusionMatrixLadder

## 范围与来源

本贡献把团队已提交竞赛归档仓的 ConfusionMatrix Host/Kernel 实现接入正式仓实验区，使用独立注册名 `ConfusionMatrixLadder`，不覆盖现有同名算子。最终名称和分类以社区需求评审意见为准。

- 原贡献者：`sohnkee`；本次集成提交者：`dhltat`。
- 来源：[竞赛归档 PR #3570](https://gitcode.com/cann/cann-ops-competitions/pull/3570)。
- 独立注册名用于保留竞赛接口。正式仓接纳前需确认 index 分类、越界标签行为、可选 weights 及全部 dtype 组合。
- 保留原 Host 调度和 Kernel 数值实现，仅调整注册符号、文件名、构建接入和交付文档；历史平台结果不能替代本次集成验证。

## 接口和计算

labels、predictions 为 INT32/INT64；weights 可选，支持 INT32/INT64/FP32；输出支持 INT32/INT64/FP32，具体组合见注册文件。num_classes 显式给出正整数。

y[i,j] = sum(weights[k] for labels[k]==i and predictions[k]==j)，无 weights 时每项权重为 1。

目标配置为 `ascend910b`（Atlas A2）。本 PR 不提供自动生成的 aclnn 接口；示例通过 `aclopCompileAndExecute` 调用上述注册名。Host 根据元信息决定 tiling，张量计算在 Kernel 完成。

## 调度策略

根据类别数、输入长度及数据类型选择局部统计与输出分工，Host 只使用张量元信息。

保留的尺寸分支用于历史性能调优，不代表对任意 shape、设备和输入值已经完成正式仓验证。请先跑精度，再比较相同 shape/dtype/设备的性能。

## 构建及测试

从仓库根目录使用项目标准构建入口：

```bash
bash build.sh --pkg --experimental --soc=ascend910b --ops=confusion_matrix_ladder
bash build.sh --experimental --soc=ascend910b --ops=confusion_matrix_ladder -u --ophost
```

安装构建出的自定义 OPP 包并设置其环境后，运行数值烟测（须 Ascend 910B 和 CANN 开发环境）：

```bash
cmake -S experimental/index/confusion_matrix_ladder/examples -B /tmp/confusion_matrix_ladder-example
cmake --build /tmp/confusion_matrix_ladder-example
/tmp/confusion_matrix_ladder-example/test_aclop_confusion_matrix_ladder 0
```

Host UT 调用实际注册的推导函数并核对输出形状；示例实际执行 Device 算子，将结果与独立 CPU 公式比较，不以启动成功代替数值通过。

## 验证状态

已完成原始快照文件摘要、注册名唯一性、相对 include 和改动范围检查。本地是 Windows，未执行 CANN 编译、Host UT 或 NPU 数值烟测；上述命令待具备环境后运行，官方 CI 状态以本 PR 最新提交为准。保留对原始算法的待验证项，不宣称已达到生产可用。
