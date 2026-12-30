# AdvanceStep

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>         |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>  |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>     |     ×    |
|  <term>Atlas training products</term>    |     ×    |

## Function

- Operator function:

  vLLM is a high-performance LLM inference and serving framework that focuses on optimizing the inference efficiency of large language models. Its core features include PageAttention and efficient memory management. The main role of the advance_step operator is to advance the inference step, that is, to update the model state at each generation step and generate new input_tokens, input_positions, seq_lens, and slot_mapping, improving the inference efficiency of vLLM.

- Formula:

  The following formulas apply only to the **V1 path** (when neither or only one of the optional inputs spec_token/accepted_num is passed, num_seqs > num_queries). The V2 speculative-sampling path (both optional inputs passed) has different output semantics; see the function description in [aclnnAdvanceStepV2](./docs/aclnnAdvanceStepV2_en.md).

  Let $i \in [0, num_queries)$ be the query row index, $pos_i$ the pre-update $seq_lens[i]$, and $block_tables_flat$ the row-flattened one-dimensional view of $block_tables$:

  $$
  block_tables_stride = block_tables.stride(0)
  $$

  $$
  input_tokens[i] = sampled_token_ids[i, 0]
  $$

  $$
  input_positions[i] = pos_i
  $$

  $$
  seq_lens[i] = pos_i + 1
  $$

  $$
  slot_mapping[i] = block_tables_flat[block_tables_stride * i + \lfloor pos_i / block_size \rfloor] * block_size + (pos_i \% block_size)
  $$

  The V1 path (optional inputs not passed, num_seqs > num_queries) additionally clears all padding rows: for every $j \in [num_queries, num_seqs)$ it writes $input_tokens[j]=0$, $input_positions[j]=0$, and $slot_mapping[j]=-1$ (the padding rows of $seq_lens$ keep their input values).

## Parameters

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data type</th>
      <th>Data format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>input_tokens</td>
      <td>Input/Output</td>
      <td>Input/Output input_tokens in the formula.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>sampled_token_ids</td>
      <td>Input</td>
      <td>Input sampled_token_ids in the formula.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input_positions</td>
      <td>Input/Output</td>
      <td>Input/Output input_positions in the formula.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
     <tr>
      <td>seq_lens</td>
      <td>Input/Output</td>
      <td>Input/Output seq_lens in the formula.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>slot_mapping</td>
      <td>Input/Output</td>
      <td>Input/Output slot_mapping in the formula.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>block_tables</td>
      <td>Input</td>
      <td>Input block_tables in the formula.</td>
      <td>INT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>num_seqs</td>
      <td>Attribute</td>
      <td><ul><li>Records the number of input seqs, and its size is consistent with the length of seq_lens.</li><li>The value range is positive integers greater than 0.</li><li>In the V1 path, num_seqs is greater than num_queries; in the V2 path, num_seqs is equal to num_queries.</li></ul></td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>num_queries</td>
      <td>Attribute</td>
      <td><ul><li>Records the number of input Queries, and its size is consistent with the length of the first dimension of sampled_token_ids.</li><li>The value range is positive integers greater than 0.</li></ul></td>
      <td>INT</td>
      <td>-</td>
    </tr>
      <tr>
      <td>block_size</td>
      <td>Attribute</td>
      <td><ul><li>Size of each block.</li><li>The value range is positive integers greater than 0.</li></ul></td>
      <td>INT64</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

### Host-side validation constraints (validated at the compilation/tiling stage; if not satisfied, an error is reported and execution terminates)

- Data types: all inputs and outputs support only INT64.
- Data formats: all inputs support only the ND format.
- Attribute constraints: num_seqs, num_queries, and block_size must be integers greater than 0, and num_seqs must be less than 200000000.
- Shape constraints (neither spec_token nor accepted_num is passed, V1 path):
  - The first-dimension length of input_tokens, input_positions, seq_lens, slot_mapping, and block_tables must equal num_seqs.
  - The shape of sampled_token_ids must be [num_queries, 1].
  - num_seqs must be greater than num_queries.
- Shape constraints (both spec_token and accepted_num are passed, V2 path):
  - The shape of input_tokens, input_positions, seq_lens, and slot_mapping must be [num_seqs * (1 + specNum)], where specNum is the length of the second dimension of spec_token and must be greater than 0.
  - The shape of sampled_token_ids must be [num_seqs, (1 + specNum)], the shape of spec_token must be [num_seqs, specNum], and the shape of accepted_num must be [num_seqs].
  - The shape of block_tables must be [num_seqs, block_tables_stride], and the second-dimension length block_tables_stride must be greater than 0.
  - num_seqs must be equal to num_queries.
  - spec_token and accepted_num must be passed together or omitted together (passing an empty tensor counts as not passing); when only one of them is passed or neither is passed, the V1 path is used, and spec_token/accepted_num do not participate in the computation. When spec_token is an empty tensor (specNum is 0), the V2 path is not used. For the no-speculative-decoding scenario, evaluate aclnnAdvanceStep, but note that the V1 path requires num_seqs to be greater than num_queries, which differs from the V2 path constraint (num_seqs equals num_queries); it is not a direct equivalent replacement.
- All mandatory inputs do not support empty tensors (implied by the shape constraints above: the first dimension is not less than 1).

### User guarantee constraints (involving data content or memory layout; the host side cannot validate them, and the caller guarantees them. Violations may cause computation errors or out-of-bounds access)

- All input tensors must be contiguous, and non-contiguous tensors are not supported.
- The data values of input_tokens, sampled_token_ids, input_positions, seq_lens, slot_mapping, and block_tables must be valid values consistent with the business semantics (non-negative integers, such as token IDs, sequence lengths, block numbers, and physical slots; 0 is a legal value).
- The second-dimension length of block_tables must be greater than the maximum value in seq_lens divided by block_size, ensuring that the block table can cover the maximum block index of all sequences.
- Out-of-range violations (such as negative positions or positions beyond the block_tables coverage) are out-of-contract inputs: when the lookup column index falls outside the row-local block_tables coverage ($q = pos/block_size \notin [0, block_tables_stride)$), both the V1 and V2 paths defensively write 0 — both the block number and the remainder are masked, and no out-of-bounds GM read occurs. This behavior is defined as the public contract for the V1 path (out-of-range rows get slot_mapping=0 while the other outputs are computed from the input values by the formulas, mirrored by golden; out-of-contract value-range cases can be accuracy-compared). For the V2 path, when position values exceed the int32 representable range, the kernel (int32 pipeline) and golden (int64 computation) have representation differences; value consistency is not guaranteed in that subdomain.

## Invocation Description

| Invocation method | Invocation sample                                                                   | Description                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn invocation | [test_aclnn_advance_step](./examples/test_aclnn_advance_step.cpp) | Invokes the AdvanceStep operator through the [aclnnAdvanceStep](./docs/aclnnAdvanceStep_en.md) interface.    |
| aclnn invocation | [test_aclnn_advance_step_v2](./examples/test_aclnn_advance_step_v2.cpp) | Invokes the AdvanceStep operator through the [aclnnAdvanceStepV2](./docs/aclnnAdvanceStepV2_en.md) interface.    |
| Graph-mode invocation | -   | Invokes the AdvanceStep operator by building a graph through the [operator IR](./op_graph/advance_step_proto.h). |
