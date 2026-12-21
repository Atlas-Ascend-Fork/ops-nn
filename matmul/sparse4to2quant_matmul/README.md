# Sparse4to2QuantMatmul

## 产品支持情况

| 产品 | 是否支持 |
| --- | --- |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |

## 功能说明

- 算子功能：对左矩阵和按4:2稀疏规则压缩的右矩阵进行量化矩阵乘，反量化后加上可选偏置。
- 计算公式：

  $$
  y = (x @ W) \odot x\_scale \odot sparse\_weight\_scale + bias
  $$

  其中，$W$ 表示由稀疏权重和索引确定的逻辑右矩阵，$@$ 表示矩阵乘，$\odot$ 表示按广播规则逐元素相乘。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| x | 输入 | 矩阵乘的左矩阵。 | INT8 | ND |
| sparse_weight | 输入 | 压缩后的稀疏右矩阵，对应aclnn接口的`sparseWeight`。 | INT8 | FRACTAL_NZ |
| index | 输入 | 压缩右矩阵时生成的索引。 | UINT8 | ND |
| x_scale | 输入 | 左矩阵的反量化参数，对应aclnn接口的`xScale`。 | FLOAT32 | ND |
| sparse_weight_scale | 输入 | 右矩阵的反量化参数，对应aclnn接口的`sparseWeightScale`。 | FLOAT32 | ND |
| bias | 可选输入 | 反量化后累加的偏置，未传入时按0处理。 | BFLOAT16 | ND |
| y | 输出 | 计算结果，对应aclnn接口的`out`。 | BFLOAT16 | ND |
| dtype | 属性 | 输出数据类型，仅支持BFLOAT16。aclnn接口从`out`获取该值。 | INT64 | - |

## 约束说明

- 输入`x`的shape为`[M, K]`，输出shape为`[M, N]`。`M`、`N`的取值范围为`[1, INT32_MAX]`，`K`的取值范围为`[1, 65535]`。
- `sparseWeight`和`index`须配套使用[aclnnTransSparse4to2Para](docs/aclnnTransSparse4to2Para.md)返回的数据，保留全部补齐部分。两者的逻辑shape分别为`[N, ceil(K / 8) * 4]`和`[N, ceil(K / 8)]`。
- 创建`aclTensor`时，`sparseWeight`的存储格式须设为`FRACTAL_NZ`，`index`的存储格式须设为`ND`。两者均须保留压缩接口返回的四维`StorageShape`。矩阵乘接口不进行数据重排。
- 不支持空Tensor。
- 不支持非连续Tensor。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API | [test_aclnn_sparse4to2quant_matmul](examples/test_aclnn_sparse4to2quant_matmul.cpp) | 通过[aclnnSparse4to2QuantMatmulWeightNz](docs/aclnnSparse4to2QuantMatmulWeightNz.md)调用算子。 |
