# LRUCacheV2

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
| <term>Ascend 960DT系列产品</term> |√|
| <term>Ascend 950PR&950DT系列产品</term> |√|
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> |      ×     |
| <term>Atlas推理系列产品</term> |      ×     |
| <term>Atlas训练系列产品</term> |      ×     |

## 功能说明

- 算子功能：面向推荐系统嵌入表的组相联（set-associative）LRU 缓存。`way_num` 固定为 64，`set_num = tag_num / 64`，index 的组号为 `(index >> log2(pre_route_count)) % set_num`。每个 cache 槽位有一个**最近使用时间戳**，时间戳和调用计数器保存在算子 workspace 中并**跨调用保留**，因此"最近使用"是跨调用度量的。算子分两个阶段处理 `index_list`：
  - **阶段 1（分类）**：所有 index 基于**初始** `tag` 状态判定命中/未命中，此阶段不修改 `tag`。命中：该表项的时间戳刷成**本次调用的时间戳**，该组的 `cache_count` 加 1（按命中**次数**计，重复命中重复累加），并在 `index_offset_list` 中输出其在 cache 中的元素偏移；未命中：`index_offset_list` 输出 -1，index 记入所属组的未命中列表。由于不修改 `tag`，同一 index 在一次调用中重复未命中时仍判定为未命中。
  - **阶段 2（换入换出）**：每个组独立按顺序回放未命中列表，最多换入 `way_num − cache_count` 个。第 k 个换入的淘汰对象为该组内按时间戳**升序**的第 k 个表项（时间戳相同时取 way 编号**大**者）：跨调用最久未使用的最先淘汰，本次命中的表项时间戳最大、不会被淘汰。淘汰时将被淘汰表项回写到 `data`，再从 `data` 载入缺失 index 的嵌入到 cache，更新 `tag`，并把该槽位的时间戳刷成本次调用的时间戳。换不下的未命中是该组的**溢出**，输出到 `not_in_cache_index_list`。
  - `is_last_call` **等于 1** 时为收尾调用（其他值一律按增量处理），调用计数器仍加 1，把整个 cache 全量回写 `data`（用于收尾）；`index_offset_list`、`not_in_cache_index_list`、`not_in_cache_number` 均写 0，使输出不依赖缓冲区初值。

> ⚠️ 约束：`data`、`cache`、`tag` 为原地更新（输入/输出同名、共享内存），算子对其就地读写。阶段 2 的载入读取的是**原地更新后**的 `data`：先前换出回写的行对后续载入可见。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1105px"><colgroup>
  <col style="width: 200px">
  <col style="width: 130px">
  <col style="width: 460px">
  <col style="width: 150px">
  <col style="width: 110px">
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
    <tr><td>index_list</td><td>输入</td><td>待访问的 index 序列，1 维。越界（< 0 或 ≥ N）的 index 视为未命中：不换入、不计入溢出，对应偏移为 -1。</td><td>INT32、INT64</td><td>ND</td></tr>
    <tr><td>data</td><td>输入</td><td>宿主嵌入表，形状 [N, embedding_dim]。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>cache</td><td>输入</td><td>GM 缓存，1 维，长度为 tag_num * embedding_dim。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>tag</td><td>输入</td><td>缓存 tag，1 维，长度为 tag_num = set_num * way_num。</td><td>INT32、INT64</td><td>ND</td></tr>
    <tr><td>is_last_call</td><td>输入</td><td>1 维张量，形状 [1]，恰好 1 个元素（0 维标量会被 tiling 拒绝）。**等于 1** 表示收尾：将每个非空 cache 槽回写 data，不处理 index_list；其他任何值（含 0）均按增量路径处理。</td><td>INT32、INT64</td><td>ND</td></tr>
    <tr><td>data</td><td>输出</td><td>与输入 data 同名、共享存储（原地更新）：淘汰的表项（收尾调用时为全部非空槽位）回写到该张量。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>cache</td><td>输出</td><td>与输入 cache 同名、共享存储（原地更新）：换入的表项写入该张量。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>tag</td><td>输出</td><td>与输入 tag 同名、共享存储（原地更新）：换入表项所在的槽位写入该 index。</td><td>INT32、INT64</td><td>ND</td></tr>
    <tr><td>index_offset_list</td><td>输出</td><td>每个 index 在 cache（展平后）中的元素偏移，即 (set_id * 64 + way_id) * embedding_dim；未命中为 -1；收尾调用时全 0。</td><td>INT32、INT64</td><td>ND</td></tr>
    <tr><td>not_in_cache_index_list</td><td>输出</td><td>本轮 cache 承载不下（溢出）的 index 列表，即各组超出换入上限 `way_num − cache_count` 的未命中；已成功换入的未命中不在此列。前 not_in_cache_number 个有效，顺序不确定；收尾调用时全 0。</td><td>INT32、INT64</td><td>ND</td></tr>
    <tr><td>not_in_cache_number</td><td>输出</td><td>1 维张量，形状 [1]，其唯一元素为溢出的未命中个数；收尾调用时为 0。</td><td>INT32、INT64</td><td>ND</td></tr>
    <tr><td>pre_route_count</td><td>属性</td><td>组号计算因子，必须为 2 的幂。</td><td>INT</td><td>-</td></tr>
  </tbody>
</table>

## 约束说明

- `way_num` 固定为 64；`tag_num` 必须为 64 的整数倍；`set_num = tag_num / 64` 必须为 2 的幂。
- `cache` 元素个数必须等于 `tag_num * embedding_dim`。
- **dtype 组合**：`index_list`、`tag`、`is_last_call` 必须为同一整型宽度（同为 INT32 或同为 INT64），`data` 与 `cache` 必须为同一浮点类型（同为 FLOAT16 或同为 FLOAT）；因此合法组合共 4 种：{INT32, INT64} × {FLOAT16, FLOAT}。`index_offset_list`、`not_in_cache_index_list`、`not_in_cache_number` 的 dtype 跟随 `index_list`。
- `pre_route_count` 必须为 2 的幂。
- **规模上界**：`tag_num ≤ 1048576`（2²⁰）；`index_list` 为 INT32 时其长度 ≤ 2³¹ − 1；cache 与 data 的总字节数（`tag_num × embedding_dim × dtype 大小`、`N × embedding_dim × dtype 大小`）均不得超过 2⁶³ − 1。超出任一上界的配置被 tiling 拒绝。
- `is_last_call` 只应取 0（增量访问）或 1（收尾回写）；取其他值时按增量路径处理。
- `index_list` 中越界的 index（`< 0` 或 `>= N`）视为未命中：不换入、不计入溢出，`index_offset_list` 对应位置为 -1。
- **int32 组合的偏移范围**：`index_offset_list` 的 dtype 跟随 `index_list`。`index_list` 为 INT32 时须满足 `(tag_num − 1) × embedding_dim ≤ 2³¹ − 1`，否则命中偏移会溢出 int32（得到既非合法偏移也非 -1 的错误值）；tiling 拒绝该形状，请改用 INT64 索引或缩小 cache。INT64 无此限制。
- **换入上限**：每个组一次调用最多换入 `way_num − cache_count`（64 − 该组本次命中次数）个未命中，小于 0 视为 0。超出的未命中为溢出：不淘汰、不载入，输出到 `not_in_cache_index_list` 并计入 `not_in_cache_number`，其 `index_offset_list` 为 -1。`cache_count` 按命中**次数**计，因此同一表项重复命中会多次占用换入名额；某组一次调用命中次数 ≥ 64 时，该组全部未命中溢出。
- **`tag` 须为规整状态**：`tag[i]` 为 `[0, N)` 内的值时，其归属组必须等于 `i / 64`；`[0, N)` 外的值视为空槽，不参与命中与回写。否则不同组可能并发读写同一行 `data`，设备上的结果与串行参考不一致。
- **跨调用状态**：时间戳与调用计数器保存在 workspace 中，依赖 runtime 在同一张图反复执行时复用 workspace（GE 图模式已实测成立，首次为零初始化）。workspace 中设有校验字，不匹配时（首次调用、新分配的 workspace、或 `tag_num` 变化）自动重置，退化为仅本次调用内的 LRU。
- `not_in_cache_index_list` 中前 `not_in_cache_number` 个元素的顺序在设备上不确定（跨组并发分配），比较时需先排序。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|----------|----------|------|
| 图模式调用 | [test_geir_lru_cache_v2](./examples/test_geir_lru_cache_v2.cpp) | 通过[算子IR](./op_graph/lru_cache_v2_proto.h)构图方式调用LRUCacheV2算子。|
