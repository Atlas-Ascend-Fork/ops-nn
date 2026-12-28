# GroupNormAffineLadder

## 范围与来源

本贡献把团队已提交竞赛归档仓的 GroupNorm Host/Kernel 实现接入正式仓实验区，使用独立注册名 `GroupNormAffineLadder`，不覆盖现有同名算子。最终名称和分类以社区需求评审意见为准。

- 原贡献者：`weixin_63345884`；本次集成提交者：`dhltat`。
- 来源：[竞赛归档 PR #3121](https://gitcode.com/cann/cann-ops-competitions/pull/3121)。
- 与已有返回统计量/多布局的 GroupNorm 接口分开。保留九月 #524626 快照，需补全 FP16/BF16、近常数输入及各分支边界数值验证。
- 保留原 Host 调度和 Kernel 数值实现，仅调整注册符号、文件名、构建接入和交付文档；历史平台结果不能替代本次集成验证。

## 接口和计算

x 为 FP16/BF16/FP32，形状 [N,C,...]；gamma、beta 为 FP32 [C]；num_groups 为正数且整除 C；epsilon 默认 1e-5；只返回 y。

每个样本、每组在 (C/G)*spatial 个元素上求均值和有偏方差，y = (x-mean)/sqrt(variance+epsilon)*gamma+beta。

目标配置为 `ascend910b`（Atlas A2）。本 PR 不提供自动生成的 aclnn 接口；示例通过 `aclopCompileAndExecute` 调用上述注册名。Host 根据元信息决定 tiling，张量计算在 Kernel 完成。

## 调度策略

结合组数、每组长度和片上容量分配归约与输出工作，复用统计量，选择驻留和分块输出路径。

保留的尺寸分支用于历史性能调优，不代表对任意 shape、设备和输入值已经完成正式仓验证。请先跑精度，再比较相同 shape/dtype/设备的性能。

## 构建及测试

从仓库根目录使用项目标准构建入口：

```bash
bash build.sh --pkg --experimental --soc=ascend910b --ops=group_norm_affine_ladder
bash build.sh --experimental --soc=ascend910b --ops=group_norm_affine_ladder -u --ophost
```

安装构建出的自定义 OPP 包并设置其环境后，运行数值烟测（须 Ascend 910B 和 CANN 开发环境）：

```bash
cmake -S experimental/norm/group_norm_affine_ladder/examples -B /tmp/group_norm_affine_ladder-example
cmake --build /tmp/group_norm_affine_ladder-example
/tmp/group_norm_affine_ladder-example/test_aclop_group_norm_affine_ladder 0
```

Host UT 调用实际注册的推导函数并核对输出形状；示例实际执行 Device 算子，将结果与独立 CPU 公式比较，不以启动成功代替数值通过。

## 验证状态

已完成原始快照文件摘要、注册名唯一性、相对 include 和改动范围检查。本地是 Windows，未执行 CANN 编译、Host UT 或 NPU 数值烟测；上述命令待具备环境后运行，官方 CI 状态以本 PR 最新提交为准。保留对原始算法的待验证项，不宣称已达到生产可用。
