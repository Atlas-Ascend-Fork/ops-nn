# Index

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------------------------- | :------: |
| Ascend 950PR&950DT系列产品 | √ |
| <term>Atlas A3系列产品</term>| × |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：根据 `indices` 从输入张量 `x` 中取出指定位置的数据，生成输出张量 `y`。
- 通过 `aclnnIndexGetWorkspaceSize` / `aclnnIndex` 调用。
- Atlas A2 系列产品（`ascend910b`）保留原有 `IndexAiCore` 实现，使用 `arch22` 切分策略。
- Ascend 950PR&950DT 系列产品（`ascend950`）使用 `arch35` 的 `Index`，支持广播索引和符合条件的非连续视图。BOOL 索引及 DOUBLE、INT16 输入走 AICPU 路径。

## Ascend 950PR 优化

递归智核贡献了 Ascend 950PR 的 `Index` 实现，替换原有的 `IndexAiCore` 路径。在参考测试的冷 L2 场景下，加速比为 1.90×。

- 根据索引数量、数据类型、行宽和片上可用空间选择点采集、按行采集、宽行分块或批量采集。未满足条件时使用通用切分路径。
- 宽行分块和批量采集在输出大小达到 128 MiB 时禁用输出写入的 L2 缓存，减少对输入数据的驱逐。

## 参数说明

<table style="table-layout: fixed; width: 1200px"><colgroup>
  <col style="width: 140px">
  <col style="width: 120px">
  <col style="width: 340px">
  <col style="width: 350px">
  <col style="width: 120px">
  <col style="width: 130px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>待索引的输入张量，对应 aclnn 接口中的 self。</td>
      <td>FLOAT、DOUBLE、FLOAT16、BFLOAT16、INT16、INT32、INT64、INT8、UINT8、BOOL（Ascend 950 系列另支持 COMPLEX64）</td>
      <td>ND</td>
      <td>Atlas A2 为 0-8，Ascend 950 为 1-8</td>
    </tr>
    <tr>
      <td>indexed_sizes</td>
      <td>输入</td>
      <td>内部元数据，记录被索引维度信息，由 aclnn 接口根据 self 和 indices 生成。</td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
    </tr>
    <tr>
      <td>indexed_strides</td>
      <td>输入</td>
      <td>内部元数据，Ascend 950 记录输出形状，Atlas A2 普通索引记录输入步长，BOOL 索引记录输出形状。</td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>动态输入</td>
      <td>索引张量列表。普通 AICore 路径支持 INT32、INT64。aclnn 参数检查接受 BOOL，BOOL 索引走 AICPU 路径。</td>
      <td>INT32、INT64、BOOL</td>
      <td>ND</td>
      <td>0-8</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>根据索引取出后的输出张量，数据类型需与 x 一致。</td>
      <td>FLOAT、DOUBLE、FLOAT16、BFLOAT16、INT16、INT32、INT64、INT8、UINT8、BOOL（Ascend 950 系列另支持 COMPLEX64）</td>
      <td>ND</td>
      <td>0-8</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 仅支持 ND 格式，不支持私有格式输入、索引或输出。
- `x`、`indices` 中每个索引张量、`y` 的 rank 均不超过 8。
- 普通索引路径要求 `indices` 数量在 `[1, x rank]` 范围内，且各索引张量 shape 可广播；输出 shape 需与接口推导结果一致。
- 输入或输出为空时，接口直接返回。Atlas A2 支持标量输入的单索引场景。
- Ascend 950 上，空索引张量表示保留对应轴。输入和输出均非空时，至少需要一个非空索引。若被索引的轴不连续，广播维度放在输出最前面。
- AICore 二进制当前配置覆盖 `ascend910b` 和 `ascend950`。

## 调用说明

| 调用方式 | 接口/文件 | 说明 |
| :------- | :-------- | :--- |
| aclnn 调用 | `op_api/aclnn_index_v2.h`（`aclnnIndexGetWorkspaceSize` / `aclnnIndex`） | 接口文档见 [aclnnIndex.md](docs/aclnnIndex.md) / [aclnnIndex_en.md](docs/aclnnIndex_en.md)，调用示例见 [test_aclnn_index.cpp](examples/test_aclnn_index.cpp)。 |
| Level0 内部调用 | `op_api/experimental_index_l0.h`（`IndexAiCore` / `Index` / `IndexAiCpu`） | aclnn 接口根据索引类型和形状选择 AICore 或 AICPU 路径。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| 递归智核 | 递归智核 | Index | 2026-12 | 新增 Ascend 950PR `arch35` 路径及点采集、按行采集、宽行分块、批量采集快路径优化。 |
