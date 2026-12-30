# DualLevelQuantBatchMatmul的Torch精度验证

Eager和ACLGraph共用一张用例表和[CPU Golden](assets/dlqbmm_e2e_golden.py)。两个输入均沿K维将两个FP4值打包为一个INT8值。CPU按ND格式解包，设备侧的x2使用FRACTAL_NZ格式。

## 用例

用例位于[opstest](https://gitcode.com/cann/opstest)仓库的`matmul/dual_level_quant_batch_matmul`目录下。Ascend 950PR&950DT系列产品使用`arch35`目录，Ascend 960DT系列产品使用`arch92`目录。每张Torch用例表有20条用例，覆盖FP16、BF16和可选的FP32偏置。表中`remark`列标注K维的两级分组，执行模式由TTK参数选择。

例如K=514时，L0有1个包含512个元素的整组和2个尾部元素，L1有16个各含32个元素的整组和2个尾部元素。两个输入的打包维度均为257。

## 在ops-test-kit下运行

加载配套的CANN、PyTorch和torch_npu环境。ACLGraph要求torch_npu已注册`npu_dual_level_quant_matmul`的Meta实现。以下命令假设三个仓库位于同一目录下。在Ascend 960DT系列产品上运行时，将命令中的`arch35`替换为`arch92`。

```bash
op=matmul/dual_level_quant_batch_matmul
python3 -m ttk e2e --backend npu --eager=true --aclgraph --fullgraph 1 -c=false -d=false \
  -i "../opstest/$op/arch35/ttk_e2e_torch_npu_dual_level_quant_matmul.csv" \
  --plugin "../ops-nn/$op/tests" --devices 0 --pc 1 --run 1 --seed 42 \
  --golden-mode Enable --compare close --warmup false --task-prof false -o dlqbmm_e2e.csv
```

检查结果表中的20个用例名与输入是否一致，每行`precision_status`应为`PASS`，且`eager_precision`和`graph_aclgraph_precision`均应有数值。单独验证Eager时，去掉`--aclgraph --fullgraph 1`，仅检查Eager精度。
