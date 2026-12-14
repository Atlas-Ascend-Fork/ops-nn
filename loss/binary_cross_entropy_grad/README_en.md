# BinaryCrossEntropyGrad

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>  |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>     |     √    |
|  <term>Atlas training products</term>    |     √    |

## Function

- Operator function: computes the gradient value of the binary cross entropy backpropagation.
- Formula:

  The formula of binary cross entropy is as follows:

  $$
  z_i = - weight_i \cdot (y_i \cdot ln(x_i) + (1 - y_i) \cdot ln(1- x_i))
  $$

  Here $x$ denotes the output of the previous layer of the network, that is, the forward prediction value, and $y$ denotes the label value of the sample. Compute the partial derivative of the binary cross entropy on $x$:

  $$
  \begin{aligned}
  \frac {\partial z}{\partial x} &= -weight \cdot \frac {\partial ((y_i \cdot ln(x_i) + (1-y_i) \cdot ln(1-x_i))}{\partial x} \\
  &= -weight \cdot (\frac {\partial (y \cdot ln(x))}{\partial x} + \frac {\partial ((1-y) \cdot ln(1-x))}{\partial x}) \\
  &= -weight \cdot (\frac {y}{x} - \frac {(1-y)}{1-x}) \\
  &= -weight \cdot \frac {y(1-x)-x(1-y)}{x(1-x)} \\
  &= -weight \cdot \frac {y-x}{x(1-x)} \\
  &= weight \cdot \frac {x-y}{x(1-x)}
  \end{aligned}
  $$

  $$
  \begin{aligned}
  grad\_input &= grad\_output \cdot weight \cdot \frac {x-y}{x(1-x)} \\
  out &=
  \begin{cases}
  grad\_input & \text{if reduction = none} \\
  \frac{1}{N} \cdot grad\_input & \text{if reduction = mean} \\
  grad\_input & \text{if reduction = sum}
  \end{cases}
  \end{aligned}
  $$

  where $N$ is the total number of elements of x after flattening. The mean branch is an element-wise scaling (the output shape is unchanged), and the sum branch is identical to none (no aggregation); the denominator $x(1-x)$ is clamped to a minimum of 1e-12 as described in Constraints.

## Parameters

<table style="table-layout: auto; width: 100%">
  <thead>
    <tr>
      <th style="white-space: nowrap">Parameter name</th>
      <th style="white-space: nowrap">Input/Output/Attribute</th>
      <th style="white-space: nowrap">Description</th>
      <th style="white-space: nowrap">Data type</th>
      <th style="white-space: nowrap">Data format</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td>Computation result of the previous layer in the forward pass of the network. For data type requirements, see "Data type constraint" in Constraints.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Input</td>
      <td>Label value of the sample. For data type requirements, see "Data type constraint" in Constraints; the shape can be broadcast to the shape of x.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_output</td>
      <td>Input</td>
      <td>Gradient value of the previous step in the backpropagation of the network. For data type requirements, see "Data type constraint" in Constraints; the shape can be broadcast to the shape of x.</td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>Optional input</td>
      <td>Weight of the result. For data type requirements, see "Data type constraint" in Constraints; the shape can be broadcast to the shape of x. When not passed (nullptr), the weight is treated as all ones.</td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output</td>
      <td>Output</td>
      <td>Stores the gradient computation result, with the broadcast shape of x, y and grad_output.</td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>Attribute</td>
      <td>Reduce operation applied to the gradient computation result of the binary cross entropy backward. Optional attribute; valid values are none, mean, or sum, and the default value is mean.</td>
      <td>STRING</td>
      <td>-</td>
    </tr>

  </tbody></table>

## Constraints

- Numerical stability: the denominator $x(1-x)$ in the formula is clamped to a minimum of 1e-12 to avoid division by zero.
- Value range: although the mathematical formula expects $x \in [0,1]$ and $y \in \{0,1\}$, the implementation does not validate input value ranges. Users should ensure the inputs fall within appropriate domains to avoid undefined behavior.
- Data type constraint (the available types differ between the two invocation entries):
  - When called through the aclnn interface (aclnnBinaryCrossEntropyBackward), the data types of x, y, grad_output and weight can differ: the framework derives the promotion type, converts each input to that type before computation, and then converts the computation result to the data type of output.
  - When the kernel is called directly, the data types of x, y, grad_output, weight and output must all be the same. Only three homogeneous combinations are registered, namely FLOAT16, BFLOAT16 and FLOAT32, and each of them supports reduction of none, mean or sum.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn interface  | [test_aclnn_binary_cross_entropy_backward.cpp](examples/arch35/test_aclnn_binary_cross_entropy_backward.cpp) | Calls the BinaryCrossEntropyGrad operator through the [aclnnBinaryCrossEntropyBackward](docs/aclnnBinaryCrossEntropyBackward_en.md) interface. |
