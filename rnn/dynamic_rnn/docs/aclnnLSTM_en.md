# aclnnLSTM

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:41:18.651Z pushedAt=2026-11-25T07:56:35.680Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Supported
<!-- end id6 -->

Hereinafter, the Ascend 950PR&950DT products, Atlas A3 products, and Atlas A2 products are referred to as the 950 series, A3 series, and A2 series, respectively.

## Function

- Description: The LSTM (Long Short-Term Memory) network is a special type of recurrent neural network (RNN) model. Performs LSTM network computation, receives an input sequence and initial states, and returns an output sequence and final states.
- Formula:

  $$
  \begin{aligned}
  (1)\qquad f_t &=\sigma(W_f[x_t, h_{t-1}] + b_f) \\
  (2)\qquad     i_t &=\sigma(W_i[x_t, h_{t-1}] + b_i) \\
  (3)\qquad     o_t &=\sigma(W_o[x_t, h_{t-1}] + b_o) \\
  (4)\qquad     \tilde{c}_t &=tanh(W_c[x_t, h_{t-1}] + b_c) \\
  (5)\qquad     c_t &=f_t ⊙ c_{t-1} + i_t ⊙ \tilde{c}_t \\
  (6)\qquad     c_{o}^{t} &=tanh(c_t) \\
  (7)\qquad     h_t &=o_t ⊙ c_{o}^{t} \\
  \end{aligned}
  $$

  - $x_t ∈ R^{d}$: Input vector of the LSTM unit.
  - $f_t ∈ (0, 1)^{h}$: forget gate activation vector.
  - $i_t ∈ (0, 1)^{h}$: input gate and update gate activation vector.
  - $o_t ∈ (0, 1)^{h}$: output gate activation vector.
  - $h_t ∈ (-1, 1)^{h}$: Hidden state vector, also known as the output vector of the LSTM unit.
  - $\tilde{c}_t ∈ (-1, 1)^{h}$: cell input activation vector.
  - $c_t ∈ R^{h}$: cell state vector.
  - $W_* ∈ R^{h×(d+h)}, b_* ∈ R^{h}$: the fused weight matrix and bias vector of each gate. The columns of the fused weight are arranged in the order of input $x_t$ and hidden state $h_{t-1}$.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). The "aclnnLSTMGetWorkspaceSize" API must be called first to obtain the input parameters and calculate the required workspace size according to the flow. Then the "aclnnLSTM" API is called to execute the computation.

```cpp
aclnnStatus aclnnLSTMGetWorkspaceSize(
    const aclTensor     *input,
    const aclTensorList *params,
    const aclTensorList *hx,
    const aclTensor     *batchSizes,
    bool                 hasBias,
    int64_t              numLayers,
    double               dropout,
    bool                 train,
    bool                 bidirectional,
    bool                 batchFirst,
    aclTensor           *output,
    aclTensor           *hy,
    aclTensor           *cy,
    aclTensorList       *iOut,
    aclTensorList       *jOut,
    aclTensorList       *fOut,
    aclTensorList       *oOut,
    aclTensorList       *hOut,
    aclTensorList       *cOut,
    aclTensorList       *tanhCOut,
    uint64_t            *workspaceSize,
    aclOpExecutor       **executor)
```

```cpp
aclnnStatus aclnnLSTM(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnLSTMGetWorkspaceSize

- **Parameters:**

  Let D be the number of directions (2 when bidirectional=True, otherwise 1), and num_layers corresponds to numLayers.

  <table style="table-layout: fixed; width: 1570px"><colgroup>
  <col style="width: 134px">
  <col style="width: 121px">
  <col style="width: 263px">
  <col style="width: 469px">
  <col style="width: 169px">
  <col style="width: 128px">
  <col style="width: 142px">
  <col style="width: 144px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Instruction</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Dimension (shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
   <tbody>
      <tr>
      <td>input</td>
      <td>Input</td>
      <td>Input vector of the LSTM unit.</td>
      <td>
      <ul>
          <li><strong>If a null pointer is passed in for batchSizes:</strong>
            <br>The shape format is distinguished by the batchFirst parameter:
            <ul>
              <li>batchFirst=False: (time_step, batch_size, input_size)</li>
              <li>batchFirst=True: (batch_size, time_step, input_size)</li>
            </ul>
            Description: batchFirst indicates whether the batch dimension is in the first dimension. time_step is the time dimension. batch_size is the number of samples processed at each time step. input_size is the number of input features.
          </li>
          <li><strong>If a valid batchSizes is passed in:</strong>
            <br>Shape format: (time_step * batch_size, input_size)
            <br>Description: The memory arrangement is the same as (time_step, batch_size, input_size).
          </li>
      </ul>
      </td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
      <td>2, 3</td>
      <td>√</td>
    </tr>
      <tr>
      <td>params</td>
      <td>Input</td>
      <td>Indicates the list of weight and bias tensors in the LSTM operation.</td>
  <td>
  <ul>
    <p>List length formula: <strong>D * numLayers * (hasBias ? 4 : 2)</strong></p>
    <ul>
    <li>num_layers: corresponds to the numLayers parameter, indicating the number of LSTM layers.</li>
    <li>D: D=2 when bidirectional=True, otherwise D=1.</li>
    <li>When hasBias=True, each layer in each direction contains two weights and two biases. When False, it contains only two weights.</li>
    </ul>

    <p><strong>Special scenario (bidirectional=True and hasBias=True):</strong></p>
    <p style="padding-left: 20px;">
      Layer 0 parameter arrangement: [weight_ih_0, weight_hh_0, bias_ih_0, bias_hh_0, weight_ih_reverse_0, weight_hh_reverse_0, bias_ih_reverse_0, bias_hh_reverse_0]. Subsequent layers are appended in order. For unidirectional, there is no reverse item. When there is no bias, the two biases are omitted.
    </p>

    <p><strong>Core parameter description (using layer 0 as an example):</strong></p>
    <ul>
    <li>weight_ih_0: input weight parameter of layer 0, shape=(4 * hidden_size, cur_input_size)
      <br>Note: cur_input_size is the number of input features of each layer (first layer=input_size; subsequent layers=hidden_size; bidirectional=2*hidden_size)
    </li>
    <li>weight_hh_0: hidden layer weight parameter of layer 0, shape=(4 * hidden_size, hidden_size)</li>
    <li>bias_ih_0: input weight bias of layer 0, shape=(4 * hidden_size)</li>
    <li>bias_hh_0: hidden layer weight bias of layer 0, shape=(4 * hidden_size)</li>
    </ul>
    </ul>
  </td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
      <td>-</td>
      <td>√</td>
    </tr>
      <tr>
      <td>hx</td>
      <td>Optional input</td>
      <td>Indicates the list of initial hidden and cell states in the LSTM operation.</td>
      <td>The non-null state list is arranged as [h_0, c_0], each with shape (D * num_layers, batch_size, hidden_size), not affected by batchFirst.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
      <td>-</td>
      <td>√</td>
    </tr>
      <tr>
      <td>batchSizes</td>
      <td>Optional input</td>
      <td>Indicates the valid batch quantity that actually participates in the computation at each time step. When nullptr is passed in, the input is in fixed-length mode. Otherwise, it is in variable-length mode.</td>
      <td>Shape is (time_step,). The elements should be arranged in descending order. The element values are positive integers and do not exceed the total batch quantity. The first element value should be equal to the total batch quantity.</td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
      <tr>
      <td>hasBias</td>
      <td>Input</td>
      <td>Indicates whether biases are provided. If True, each layer and direction in the params list contains two weights and two biases; if False, it contains only two weights.</td>
      <td>/</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>numLayers</td>
      <td>Input</td>
      <td>Indicates the number of LSTM layers.</td>
      <td>Must be greater than 0.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
       <tr>
      <td>dropout</td>
      <td>Input</td>
      <td>Indicates the probability of the random mask.</td>
      <td>Dropout computation is not supported currently. See Constraints for the value requirement.</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
       <tr>
      <td>train</td>
      <td>Input</td>
      <td>Indicates whether it is training mode.</td>
      <td>When train=True, the caller must provide seven saved output lists. When train=False, these lists are not written. Backward computation requires a separate call to aclnnLstmBackward.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>bidirectional</td>
      <td>Input</td>
      <td>Indicates whether it is bidirectional.</td>
      <td>See Constraints for the supported range of each product.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
       <tr>
      <td>batchFirst</td>
      <td>Input</td>
      <td>Indicates whether the batch dimension of input and output is in the first axis.</td>
      <td>The dimension order of hx, hy, cy, and the seven saved output lists is fixed. See the shape description of each parameter.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
       <tr>
      <td>output</td>
      <td>Output</td>
      <td>Indicates the output result of each time step of the last layer in the LSTM operation.</td>
      <td><ul><li>If a null pointer is passed in for batchSizes:<br>When batchFirst=False, the shape supports three dimensions (time_step, batch_size, D * hidden_size). Otherwise, it supports three dimensions (batch_size, time_step, D * hidden_size).</li><li>If a valid batchSizes is passed in:<br>The shape should be (time_step, batch_size, D * hidden_size).</li></ul></td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hy</td>
      <td>Output</td>
      <td>Indicates the hidden layer of the last time step of each layer in the LSTM operation (the output of formula (7)).</td>
      <td>The shape supports three dimensions (D * num_layers, batch_size, hidden_size)</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>cy</td>
      <td>Output</td>
      <td>Indicates the cell state of the last time step of each layer in the LSTM operation (the output of formula (5)).</td>
      <td>The shape supports three dimensions (D * num_layers, batch_size, hidden_size)</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
      <tr>
      <td>iOut</td>
      <td>Output</td>
      <td>Indicates the activation value of the input gate of each layer in the LSTM operation (sigmoid output, the output of formula (2)).</td>
      <td>When train=True, it is a mandatory output list with length D * num_layers. Each tensor has shape (time_step, batch_size, hidden_size), the same dtype as input, and is always time-first. When train=False, it is not written.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
      <tr>
      <td>jOut</td>
      <td>Output</td>
      <td>Indicates the candidate cell state of each layer in the LSTM operation (tanh output, the output of formula (4)).</td>
      <td>When train=True, it is a mandatory output list with length D * num_layers. Each tensor has shape (time_step, batch_size, hidden_size), the same dtype as input, and is always time-first. When train=False, it is not written.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
      <tr>
      <td>fOut</td>
      <td>Output</td>
      <td>Indicates the activation value of the forget gate of each layer in the LSTM operation (sigmoid output, the output of formula (1)).</td>
      <td>When train=True, it is a mandatory output list with length D * num_layers. Each tensor has shape (time_step, batch_size, hidden_size), the same dtype as input, and is always time-first. When train=False, it is not written.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
      <tr>
      <td>oOut</td>
      <td>Output</td>
      <td>Indicates the activation value of the output gate of each layer in the LSTM operation (sigmoid output, the output of formula (3)).</td>
      <td>When train=True, it is a mandatory output list with length D * num_layers. Each tensor has shape (time_step, batch_size, hidden_size), the same dtype as input, and is always time-first. When train=False, it is not written.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
      <tr>
      <td>hOut</td>
      <td>Output</td>
      <td>Indicates the hidden layer of each layer in the LSTM operation (the output of formula (7)).</td>
      <td>When train=True, it is a mandatory output list with length D * num_layers. Each tensor has shape (time_step, batch_size, hidden_size), the same dtype as input, and is always time-first. When train=False, it is not written.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
      <tr>
      <td>cOut</td>
      <td>Output</td>
      <td>Indicates the cell state of each time step of each layer in the LSTM operation (the output of formula (5)).</td>
      <td>When train=True, it is a mandatory output list with length D * num_layers. Each tensor has shape (time_step, batch_size, hidden_size), the same dtype as input, and is always time-first. When train=False, it is not written.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
      <tr>
      <td>tanhCOut</td>
      <td>Output</td>
      <td>Indicates the output of the cell state of each time step of each layer in the LSTM operation after the tanh activation function (the output of formula (6)).</td>
      <td>When train=True, it is a mandatory output list with length D * num_layers. Each tensor has shape (time_step, batch_size, hidden_size), the same dtype as input, and is always time-first. When train=False, it is not written.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>

    <tr>
      <td>workspaceSize</td>
      <td>Output</td>
      <td>Returns the workspace size that needs to be allocated on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>executor</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **Return value**

    aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

    The first-phase API performs input parameter validation and returns an error in the following scenarios:
    <table style="table-layout: fixed; width: 1048px"><colgroup>
    <col style="width: 319px">
    <col style="width: 108px">
    <col style="width: 621px">
    </colgroup>
    <thead>
      <tr>
        <th>Error Code</th>
        <th>Error Code</th>
        <th>Description</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td>If the passed-in parameter is a mandatory input, output, or mandatory attribute, and it is a null pointer.</td>
      </tr>
      <tr>
        <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="6">161002</td>
        <td>If the passed-in parameter is aclTensor or aclTensorList, and the data type is not within the supported range.</td>
      </tr>
      <tr>
        <td>If the passed-in parameter type is aclTensor or aclTensorList, and the data types are different.</td>
      </tr>
      <tr>
        <td>If the passed-in parameter type is aclTensor or aclTensorList, and the shape does not meet the corresponding shape requirement.</td>
      </tr>
      <tr>
        <td>numLayers or the number of parameters does not meet the requirements in Constraints.</td>
      </tr>
      <tr>
        <td>bidirectional, dropout, or time_step does not meet the requirements in Constraints.</td>
      </tr>
      <tr>
        <td>The dimension, tensor storage size, or on-chip resource requirements do not meet the requirements in Constraints.</td>
      </tr>
    </tbody>
    </table>

## aclnnLSTM

- **Parameters:**

  <table style="table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnLSTMGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the Stream for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Determinism: aclnnLSTM defaults to a deterministic implementation.
- The dimension of input is determined by batchSizes: 3 when batchSizes=nullptr, and 2 when batchSizes is non-null.
- The non-packed path allows hx to be nullptr or a list of length 0, in which case the initial state is 0. When train=False, the seven saved output lists can be nullptr. The computation of the number of layers and the number of parameters must not overflow INT64.
- Non-packed input means batchSizes=nullptr, and input is a complete three-dimensional tensor [time_step, batch_size, input_size] or [batch_size, time_step, input_size], determined by batchFirst. Each sequence computes the complete time_step steps. Zero padding is not automatically recognized as invalid time steps. Non-contiguous tensors are supported.
- FLOAT32, FLOAT16, and BFLOAT16 correspond to ACL_FLOAT, ACL_FLOAT16, and ACL_BF16, respectively. BFLOAT16 applies only to the non-packed input path of the 950 series. The floating-point input, saved states, and output of the same call must use the same dtype as input. batchSizes uses INT64.

- If backward is required, call [aclnnLstmBackward](../../single_layer_lstm_grad/docs/aclnnLstmBackward.md) separately after the forward pass is complete. Pass the saved lists as iOut→i, jOut→g, fOut→f, oOut→o, hOut→h, cOut→c, tanhCOut→tanhc. Also provide the upstream gradients of output, hy, and cy respectively. The forward and backward input, parameters, initial state, and attributes must correspond to the same computation.

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT products</term>, non-packed input (batchSizes=nullptr):
  - Supports multiple layers, bidirectional, hasBias=True/False, batchFirst=True/False, and train=True/False.
  - dropout is restricted only when it actually takes effect: it must be 0 when train=True and numLayers>1, otherwise ACLNN_ERR_PARAM_INVALID is returned; when train=False or numLayers=1, the parameter does not take effect and is unrestricted.
  - When bidirectional, both directions are computed by DynamicRNN with identical numerical implementation; the unidirectional path is computed layer by layer by SingleLayerLstm, which differs numerically from the bidirectional implementation.
  - Bidirectional supports only FLOAT32 and FLOAT16: DynamicRNN used by the bidirectional path does not implement BFLOAT16, so bidirectional=True together with BFLOAT16 returns ACLNN_ERR_PARAM_INVALID.
  - time_step must be greater than or equal to 0. batch_size, input_size, and hidden_size are allowed to be 0. When time_step=0, it is an empty sequence: SingleLayerLstm is not started, the common output y and saved states are empty, and hy and cy take the initial state (zero when hx is empty). When batch_size=0 or hidden_size=0, the common output is empty and SingleLayerLstm is not started. When input_size=0 but batch_size and hidden_size are non-zero, the recurrent state and bias contribution are still computed. The empty-shape and padding rules above describe the unidirectional path; the bidirectional path follows the general semantics of other products.
  - The caller provides tensors according to the logical shape. input_size/hidden_size are not required to be multiples of 8. Physical padding and output cropping are completed by ACLNN. When the padded dimension, storage size, or on-chip resource requirements exceed the supported range, an error is returned.
  - When train=True, the seven types of saved states must use the same dtype as input and be passed to the corresponding backward call.
  - The unidirectional path supports FLOAT32, FLOAT16, and BFLOAT16, computed layer by layer by SingleLayerLstm; see above for the dtype range of the bidirectional path.
  - The 950 series non-packed forward accepts ND and non-private formats such as NCL. If the saved states are subsequently passed directly to aclnnLstmBackward, NCL descriptors should be used for the three-dimensional input, initial state, and seven types of saved states according to the requirements of that API, and ND should be used for weight and bias. The logical shape is still interpreted according to batchFirst. The three-dimensional descriptor of the backward API must be NCL. For details, see [backward API format requirements](../../single_layer_lstm_grad/docs/aclnnLstmBackward_en.md#constraints).
- <term>Ascend 950PR&950DT products</term>, variable-length input (batchSizes non-null): uses the existing variable-length path, supporting only FLOAT32 and FLOAT16.
<!-- end id7 -->

<!-- npu="A3,910b,910,310p" id8 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>, <term>Atlas training products</term>, <term>Atlas inference products</term>: the existing input path supports only FLOAT32 and FLOAT16, and does not support BFLOAT16.
<!-- end id8 -->

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file main.cpp
 */

#include <iostream>
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_lstm.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

void PrintOutResult(const std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr, size * sizeof(resultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // Boilerplate: AscendCL initialization.
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate device-side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host-side data to device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create aclTensor.
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

template <typename T>
int CreateAclTensorList(
    const std::vector<std::vector<int64_t>>& shapes, void** deviceAddr, aclDataType dataType, aclTensorList** tensor,
    T initVal = 1)
{
    int size = shapes.size();
    aclTensor* tensors[size];
    for (int i = 0; i < size; i++) {
        std::vector<T> hostData(GetShapeSize(shapes[i]), initVal);
        int ret = CreateAclTensor<T>(hostData, shapes[i], deviceAddr + i, dataType, tensors + i);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }
    *tensor = aclCreateTensorList(tensors, size);
    return ACL_SUCCESS;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream. See the AscendCL external API list.
    // Fill in deviceId according to the actual device.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Construct input and output. Custom construction is required according to the API definition.
    int time_step = 1;
    int batch_size = 1;
    int hidden_size = 1;
    int input_size = hidden_size;
    int64_t numLayers = 1;
    bool isbias = false;
    bool batchFirst = false;
    bool bidirectional = false;
    bool isTraining = true;
    int64_t d_scale = bidirectional == true ? 2 : 1;

    std::vector<int64_t> inputShape = {time_step, batch_size, input_size};
    std::vector<int64_t> outputShape = {time_step, batch_size, d_scale * hidden_size};
    std::vector<int64_t> hycyShape = {numLayers * d_scale, batch_size, hidden_size};
    std::vector<std::vector<int64_t>> paramsListShape = {};

    std::vector<std::vector<int64_t>> outIListShape = {};
    std::vector<std::vector<int64_t>> outJListShape = {};
    std::vector<std::vector<int64_t>> outFListShape = {};
    std::vector<std::vector<int64_t>> outOListShape = {};
    std::vector<std::vector<int64_t>> outHListShape = {};
    std::vector<std::vector<int64_t>> outCListShape = {};
    std::vector<std::vector<int64_t>> outTanhCListShape = {};

    auto cur_input_size = input_size;
    for (int i = 0; i < numLayers; i++) {
        paramsListShape.push_back({hidden_size * 4, cur_input_size});
        paramsListShape.push_back({hidden_size * 4, hidden_size});

        outIListShape.push_back({time_step, batch_size, hidden_size});
        outJListShape.push_back({time_step, batch_size, hidden_size});
        outFListShape.push_back({time_step, batch_size, hidden_size});
        outOListShape.push_back({time_step, batch_size, hidden_size});
        if (isTraining == true) {
            outHListShape.push_back({time_step, batch_size, hidden_size});
            outCListShape.push_back({time_step, batch_size, hidden_size});
        } else {
            outHListShape.push_back({batch_size, hidden_size});
            outCListShape.push_back({batch_size, hidden_size});
        }
        outTanhCListShape.push_back({time_step, batch_size, hidden_size});
        cur_input_size = hidden_size;
    }

    void* inputDeviceAddr = nullptr;
    void* paramsListDeviceAddr[2 * numLayers];

    void* outputDeviceAddr = nullptr;
    void* hyDeviceAddr = nullptr;
    void* cyDeviceAddr = nullptr;
    void* outIListDeviceAddr[numLayers];
    void* outJListDeviceAddr[numLayers];
    void* outFListDeviceAddr[numLayers];
    void* outOListDeviceAddr[numLayers];
    void* outHListDeviceAddr[numLayers];
    void* outCListDeviceAddr[numLayers];
    void* outTanhCListDeviceAddr[numLayers];

    aclTensor* input = nullptr;
    aclTensorList* params = nullptr;

    aclTensor* output = nullptr;
    aclTensor* hy = nullptr;
    aclTensor* cy = nullptr;
    aclTensorList* outIList = nullptr;
    aclTensorList* outJList = nullptr;
    aclTensorList* outFList = nullptr;
    aclTensorList* outOList = nullptr;
    aclTensorList* outHList = nullptr;
    aclTensorList* outCList = nullptr;
    aclTensorList* outTanhCList = nullptr;

    std::vector<float> inputHostData(GetShapeSize(inputShape), 1);

    ret = CreateAclTensor<float>(inputHostData, inputShape, &inputDeviceAddr, aclDataType::ACL_FLOAT, &input);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorList<float>(paramsListShape, paramsListDeviceAddr, aclDataType::ACL_FLOAT, &params, 1.0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<float> outputHostData(GetShapeSize(outputShape), 1);
    ret = CreateAclTensor<float>(outputHostData, outputShape, &outputDeviceAddr, aclDataType::ACL_FLOAT, &output);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<float> hycyHostData(GetShapeSize(hycyShape), 1);
    ret = CreateAclTensor<float>(hycyHostData, hycyShape, &hyDeviceAddr, aclDataType::ACL_FLOAT, &hy);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor<float>(hycyHostData, hycyShape, &cyDeviceAddr, aclDataType::ACL_FLOAT, &cy);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorList<float>(outIListShape, outIListDeviceAddr, aclDataType::ACL_FLOAT, &outIList, 0.0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorList<float>(outJListShape, outJListDeviceAddr, aclDataType::ACL_FLOAT, &outJList, 0.0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorList<float>(outFListShape, outFListDeviceAddr, aclDataType::ACL_FLOAT, &outFList, 0.0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorList<float>(outOListShape, outOListDeviceAddr, aclDataType::ACL_FLOAT, &outOList, 0.0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorList<float>(outHListShape, outHListDeviceAddr, aclDataType::ACL_FLOAT, &outHList, 0.0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorList<float>(outCListShape, outCListDeviceAddr, aclDataType::ACL_FLOAT, &outCList, 0.0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorList<float>(
        outTanhCListShape, outTanhCListDeviceAddr, aclDataType::ACL_FLOAT, &outTanhCList, 0.0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. Call the CANN operator library API. Modify it to the specific API name.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // Call the first-phase API of aclnnLSTM.
    ret = aclnnLSTMGetWorkspaceSize(
        input, params, nullptr, nullptr, isbias, numLayers, 0.0, isTraining, bidirectional, batchFirst, output, hy, cy,
        outIList, outJList, outFList, outOList, outHList, outCList, outTanhCList, &workspaceSize, &executor);

    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLSTMGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // Allocate device memory according to the workspaceSize computed by the first-phase API.
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // Call the second-phase API of aclnnLSTM.
    ret = aclnnLSTM(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLSTM failed. ERROR: %d\n", ret); return ret);

    // 4. (Boilerplate) Synchronously wait for the task to complete.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Obtain the output value and copy the result from device-side memory to the host side. Modify it according to the specific API definition.

    PrintOutResult(outputShape, &outputDeviceAddr);

    // 6. Release aclTensor and aclTensorList. Modify it according to the specific API definition.
    aclDestroyTensor(input);
    aclDestroyTensorList(params);
    aclDestroyTensor(output);
    aclDestroyTensor(hy);
    aclDestroyTensor(cy);
    aclDestroyTensorList(outIList);
    aclDestroyTensorList(outJList);
    aclDestroyTensorList(outFList);
    aclDestroyTensorList(outOList);
    aclDestroyTensorList(outHList);
    aclDestroyTensorList(outCList);
    aclDestroyTensorList(outTanhCList);

    // 7. Release device resources.
    aclrtFree(inputDeviceAddr);
    aclrtFree(outputDeviceAddr);
    aclrtFree(hyDeviceAddr);
    aclrtFree(cyDeviceAddr);
    for (int i = 0; i < 2 * numLayers; i++) {
        aclrtFree(paramsListDeviceAddr[i]);
    }
    for (int i = 0; i < numLayers; i++) {
        aclrtFree(outIListDeviceAddr[i]);
        aclrtFree(outJListDeviceAddr[i]);
        aclrtFree(outFListDeviceAddr[i]);
        aclrtFree(outOListDeviceAddr[i]);
        aclrtFree(outHListDeviceAddr[i]);
        aclrtFree(outCListDeviceAddr[i]);
        aclrtFree(outTanhCListDeviceAddr[i]);
    }

    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```
