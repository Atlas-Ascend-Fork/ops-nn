# BatchNorm

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     √    |
|  <term>Atlas inference products</term>    |     √    |
|  <term>Atlas training products</term>    |     √    |

## Function

- Operator function: performs batch normalization on a batch of data. The statistics of the generated data after normalization are 0 mean and 1 standard deviation.

- Formula:

  $$
  y = \frac{(x - E(x))}{\sqrt{Var(x) + ε}} * γ + β
  $$
  E(x) is the mean and Var(x) is the variance, both computed inside the operator. ε is an extremely small floating-point number that prevents the denominator from being 0.

## Parameters

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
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
      <td>x</td>
      <td>Input</td>
      <td>
      <ul><li>The input tensor for batch normalization, corresponding to `x` in the formula. Empty tensors are not supported; every dimension must be greater than 0.</li><li>The number of dimensions is determined by the data format: NHWC is 4D, NCDHW and NDHWC are 5D, and NCHW and ND are at least 2D.</li><li>For NCHW, NCDHW, and ND formats, the 2nd dimension (index 1) is the channel dimension C; for NHWC and NDHWC formats, the last dimension is the channel dimension C.</li></ul>
      </td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCHW/NHWC/NCDHW/NDHWC/ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>Input</td>
      <td>
      <ul><li>The weight for batch normalization, corresponding to `γ` in the formula.</li><li>A 1D tensor whose shape is the same as dimension C of the input x. If the input x is in ND format, the shape is the same as the second dimension of the input x.</li></ul>
      </td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>Input</td>
      <td><ul><li>The bias value for batch normalization, corresponding to `β` in the formula.</li><li>A 1D tensor whose shape is consistent with that of the input parameter scale.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mean</td>
      <td>Optional input</td>
      <td><ul><li>Training scenario: the mean before the momentum update during training, as an optional input. Inference scenario: the mean used during inference, as a required input, corresponding to `E(x)` in the formula.</li><li>A 1D tensor whose shape is consistent with that of the input parameter scale.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>variance</td>
      <td>Optional input</td>
      <td><ul><li>Training scenario: the variance before the momentum update during training, as an optional input. Inference scenario: the variance used during inference, as a required input, corresponding to `Var(x)` in the formula.</li><li>A 1D tensor whose shape is consistent with that of the input parameter scale.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>Optional attribute</td>
      <td><ul><li>A small value added to the variance to avoid division by zero, corresponding to `ε` in the formula.</li><li>The default value is 1e-4f.</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>Optional attribute</td>
      <td><ul><li>Reserved for framework compatibility. Values: "NHWC", "NCHW", "NDHWC", and "NCDHW". The default value is "NHWC".</li><li>The operator does not use this attribute to determine the data layout; the actual layout is determined by the data format of the input x.</li></ul></td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>is_training</td>
      <td>Optional attribute</td>
      <td><ul><li>Marks whether the scenario is training. true indicates the training scenario, and false indicates the inference scenario.</li><li>The default value is true.</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>exponential_avg_factor</td>
      <td>Optional attribute</td>
      <td><ul><li>The factor used for the momentum update during training.</li><li>A value within a relative tolerance of 1e-6 of 1.0 is treated as 1.0, i.e. the inputs mean and variance are not used for the momentum update.</li><li>The default value is 1.0f.</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td><ul><li>Represents the output result after batch normalization, corresponding to `y` in the formula.</li><li>The data type, data format, and shape are consistent with those of the input x.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NCHW/NHWC/NCDHW/NDHWC/ND</td>
    </tr>
    <tr>
      <td>batch_mean</td>
      <td>Output</td>
      <td><ul><li>Training mode: the mean of the current batch. When exponential_avg_factor is not close to 1.0 (see the attribute description) and both mean and variance are provided, it is the mean after the momentum update: exponential_avg_factor×mean of the current batch + (1−exponential_avg_factor)×input mean. Inference mode: equal to the input mean.</li><li>A 1D tensor whose shape is consistent with that of the input parameter scale.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>batch_variance</td>
      <td>Output</td>
      <td><ul><li>Training mode: the variance of the current batch, computed as an unbiased estimate (the biased variance multiplied by R/(R−1), where R is the number of elements per channel). When exponential_avg_factor is not close to 1.0 (see the attribute description) and both mean and variance are provided, it is the variance after the momentum update: exponential_avg_factor×unbiased variance of the current batch + (1−exponential_avg_factor)×input variance. Inference mode: equal to the input variance.</li><li>A 1D tensor whose shape is consistent with that of the input parameter scale.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_1</td>
      <td>Output</td>
      <td><ul><li>Reserved for gradient computation. Training mode: the mean of the current batch (without the momentum update; the same as the output batch_mean when no momentum update is applied). Inference mode: equal to the input mean.</li><li>A 1D tensor whose shape is consistent with that of the input parameter scale.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_2</td>
      <td>Output</td>
      <td><ul><li>Reserved for gradient computation. Training mode: stores inv_var: (1/sqrt(epsilon + variance)), where variance is the biased variance of the current batch (without the R/(R−1) correction), used for reuse in the backward gradient computation. Inference mode: equal to the input variance.</li><li>A 1D tensor whose shape is consistent with that of the input parameter scale.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reserve_space_3</td>
      <td>Output</td>
      <td><ul><li>A 1D tensor containing only one element. It exists only for TensorFlow compatibility, and the data is meaningless.</li><li>The shape is [1].</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- Empty tensors are not supported: every dimension of the input x must be greater than 0.
- The data format of the input x supports only NCHW, NHWC, NCDHW, NDHWC, and ND; other formats are rejected at the tiling stage.
- The number of dimensions is determined by the data format of the input x: NHWC is 4D, NCDHW and NDHWC are 5D, and NCHW and ND are at least 2D. For NCHW, NCDHW, and ND formats, the 2nd dimension (index 1) is the channel dimension C; for NHWC and NDHWC formats, the last dimension is the channel dimension C.
- The number of dimensions, shape, data format, and data type of the output y are consistent with those of the input x.
- scale, offset, mean, variance, and the outputs batch_mean, batch_variance, reserve_space_1, and reserve_space_2 are 1D tensors whose length equals the number of channels C; reserve_space_3 is a 1D tensor whose length is fixed to 1.
- Data types: x and y support FLOAT32, FLOAT16, and BFLOAT16; the other inputs and outputs support only FLOAT32.
- In the inference scenario (is_training=false), mean and variance are required inputs. In the training scenario, they are optional inputs; if only one of them is provided, the other does not take effect, and exponential_avg_factor is treated as 1.0. A value of exponential_avg_factor within a relative tolerance of 1e-6 of 1.0 is also treated as 1.0.
- The operator does not validate the values of epsilon or exponential_avg_factor. It is recommended that the caller ensure that epsilon is not less than 0 and that exponential_avg_factor is greater than 0 and not greater than 1.
- The data layout is determined by the data format of the input x; the attribute data_format is not involved in layout determination.
- At graph compilation, `-1` can be used to indicate an unknown dimension and `[-2]` an unknown rank. Before execution, the shape must be concretized to satisfy the preceding constraints; unresolved negative dimensions are rejected at the tiling stage.

## Invocation Description

| Invocation Method | Sample Code | Description |
| :--- | :--- | :--- |
| GE graph mode | [test_geir_batch_norm](./examples/test_geir_batch_norm.cpp) | Invokes the BatchNorm operator through graph construction using the [operator IR](./op_graph/batch_norm_proto.h). |
