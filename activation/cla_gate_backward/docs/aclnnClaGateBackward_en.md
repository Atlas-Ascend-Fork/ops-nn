# aclnnClaGateBackward

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:37:10.962Z pushedAt=2026-11-25T07:56:35.121Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: Fusion operator. Computes backward gradients of the CLA (Cross-Layer Attention) gate merge. It takes the upstream gradient G = ∂L/∂O, two original Attention outputs O_g/O_l, and two gate logits z_g/z_l as inputs, and computes and returns four gradients at one time: two Attention output gradients (dO_g, dO_l) and two gate logits gradients (dz_g, dz_l). This API does not quantize gradients: the output keeps the input precision (BF16/FP16), and no FP8 gradient is generated. The backward operator does not receive the forward sigmoid intermediate result. s_g/s_l are recomputed inside the operator.

- Formula:

  Let T be the number of tokens on this rank, N the number of attention heads, and D the value head dim.

  **Phase 1: Sigmoid recomputation (recomputed within the operator, FP32 domain)**

  - Head-wise Sigmoid gating for the two paths and their derivative terms (z_g and z_l are the two gate logits):

    $$
    s\_g = \sigma(z\_g), \qquad s\_l = \sigma(z\_l), \qquad \sigma(x) = \frac{1}{1 + e^{-x}}
    $$

  **Phase 2: Attention output gradients (element-wise chain rule, s_g/s_l broadcast along dimension D)**

  $$
  dO\_g = G \odot s\_g, \qquad dO\_l = G \odot s\_l
  $$

  **Phase 3: Gate logits gradients (chain rule + Sigmoid derivative, sum_d reduces only along head_dim D, not across tokens or heads)**

  $$
  dz\_g = \left( \sum_{d=0}^{D-1} G \odot O\_g \right) \odot s\_g \odot (1 - s\_g), \qquad
  dz\_l = \left( \sum_{d=0}^{D-1} G \odot O\_l \right) \odot s\_l \odot (1 - s\_l)
  $$

  - The products G⊙O_g/G⊙O_l and the reduction along D are both performed in the FP32 domain (completed in a single pass, with no extra memory round trips) to reduce accumulated reduction error.
  - No division/exponential overflow paths. NaN/Inf inputs propagate according to IEEE semantics (no special protection required).

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). Call the "aclnnClaGateBackwardGetWorkspaceSize" API first to obtain the workspace size required for computation and the executor that includes the operator computation process. Then call the "aclnnClaGateBackward" API to execute the computation.

```cpp
aclnnStatus aclnnClaGateBackwardGetWorkspaceSize(
    const aclTensor *gradMerged,
    const aclTensor *globalAttn,
    const aclTensor *localAttn,
    const aclTensor *globalGateLogits,
    const aclTensor *localGateLogits,
    const char      *inputAttnLayout,
    const aclTensor *gradGlobalAttnOut,
    const aclTensor *gradLocalAttnOut,
    const aclTensor *gradGlobalGateLogitsOut,
    const aclTensor *gradLocalGateLogitsOut,
    uint64_t        *workspaceSize,
    aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnClaGateBackward(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnClaGateBackwardGetWorkspaceSize

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1547px"><colgroup>
  <col style="width: 240px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 172px">
  <col style="width: 100px">
  <col style="width: 100px">
  <col style="width: 105px">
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
      <td>gradMerged (aclTensor*)</td>
      <td>Input</td>
      <td>Gradient back-propagated from the output projection to the gate merge, G in the formula.</td>
      <td><ul><li>shape=[T, N, D], N ∈ [1, 128], D only supports 128 or 256.</li><li>Does not support empty tensor.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>globalAttn (aclTensor*)</td>
      <td>Input</td>
      <td>Forward Global/CLA branch Attention output, O_g in the formula.</td>
      <td><ul><li>shape is consistent with gradMerged, [T, N, D].</li><li>Data type is consistent with gradMerged.</li><li>Does not support empty tensor.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>localAttn (aclTensor*)</td>
      <td>Input</td>
      <td>Forward Local/SWA branch Attention output, O_l in the formula.</td>
      <td><ul><li>shape is consistent with gradMerged, [T, N, D].</li><li>Data type is consistent with gradMerged.</li><li>Does not support empty tensor.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>globalGateLogits (aclTensor*)</td>
      <td>Input</td>
      <td>Forward Global gate logits, z_g in the formula.</td>
      <td><ul><li>shape=[T, N], T and N are consistent with gradMerged.</li><li>Data type is consistent with gradMerged.</li><li>Does not support empty tensor.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>localGateLogits (aclTensor*)</td>
      <td>Input</td>
      <td>Forward Local gate logits, z_l in the formula.</td>
      <td><ul><li>shape is consistent with globalGateLogits, [T, N].</li><li>Data type is consistent with gradMerged.</li><li>Does not support empty tensor.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>inputAttnLayout (const char*)</td>
      <td>Input</td>
      <td>Layout format string of the input tensor.</td>
      <td><ul><li>Currently only supports "TND".</li><li>Defaults to "TND". A null pointer is treated as the default value.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradGlobalAttnOut (aclTensor*)</td>
      <td>Output</td>
      <td>Global Attention branch gradient, dO_g in the formula.</td>
      <td><ul><li>shape=[T, N, D], consistent with globalAttn.</li><li>Data type is consistent with globalAttn.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradLocalAttnOut (aclTensor*)</td>
      <td>Output</td>
      <td>Local Attention branch gradient, dO_l in the formula.</td>
      <td><ul><li>shape=[T, N, D], consistent with localAttn.</li><li>Data type is consistent with localAttn.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradGlobalGateLogitsOut (aclTensor*)</td>
      <td>Output</td>
      <td>Global gate logits gradient, dz_g in the formula.</td>
      <td><ul><li>shape=[T, N], consistent with globalGateLogits.</li><li>Data type is consistent with globalGateLogits.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradLocalGateLogitsOut (aclTensor*)</td>
      <td>Output</td>
      <td>Local gate logits gradient, dz_l in the formula.</td>
      <td><ul><li>shape=[T, N], consistent with localGateLogits.</li><li>Data type is consistent with localGateLogits.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be applied on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which includes the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API validates the following input parameters and reports an error in the following use cases:

  <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
  <col style="width: 253px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Value</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>gradMerged, globalAttn, localAttn, globalGateLogits, localGateLogits, gradGlobalAttnOut, gradLocalAttnOut, gradGlobalGateLogitsOut, or gradLocalGateLogitsOut contains a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>The data type of the 5 path inputs is not in the supported range.</td>
    </tr>
    <tr>
      <td>The data types of the 5 path inputs are inconsistent, or the data types of the 4 path outputs are inconsistent with the corresponding inputs.</td>
    </tr>
    <tr>
      <td>The shape dimension of gradMerged, globalAttn, localAttn, globalGateLogits, or localGateLogits does not meet the requirement, or the shapes of the same type of inputs are inconsistent, or the shapes of the 4 path outputs are inconsistent with the corresponding inputs.</td>
    </tr>
  </tbody></table>

## aclnnClaGateBackward

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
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
      <td>Workspace memory address applied on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size applied on the Device side, obtained by the first-phase API aclnnClaGateBackwardGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which includes the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the task to execute.</td>
    </tr>
  </tbody></table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- The shape of the inputs `gradMerged`, `globalAttn`, and `localAttn` is `[T, N, D]`, where `N` is in the range `[1, 128]` and `D` supports only 128 or 256.
- Deterministic computation: aclnnClaGateBackward defaults to a deterministic implementation.

## Examples

The sample code is for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

  ```cpp
  #include <cstdint>
  #include <cstring>
  #include <iostream>
  #include <vector>
  #include "acl/acl.h"
  #include "aclnnop/aclnn_cla_gate_backward.h"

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
      for (auto dim : shape) {
          shapeSize *= dim;
      }
      return shapeSize;
  }

  int Init(int32_t deviceId, aclrtStream* stream)
  {
      auto ret = aclInit(nullptr);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
      ret = aclrtSetDevice(deviceId);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
      ret = aclrtCreateStream(stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
      return ACL_SUCCESS;
  }

  void Finalize(int32_t deviceId, aclrtStream stream)
  {
      (void)aclrtDestroyStream(stream);
      (void)aclrtResetDevice(deviceId);
      (void)aclFinalize();
  }

  bool CheckHardwareSupport()
  {
      const char* socName = aclrtGetSocName();
      if (socName == nullptr) {
          LOG_PRINT("Warning: Cannot get SOC name, skip hardware check\n");
          return true;
      }

      LOG_PRINT("Current SOC: %s\n", socName);
      if (strstr(socName, "Ascend950") != nullptr || strstr(socName, "ascend950") != nullptr) {
          return true;
      }

      LOG_PRINT("Warning: ClaGateBackward only supports Ascend950, current SOC '%s' is not supported. Skip test.\n",
                socName);
      return false;
  }

  // Convert float to the uint16_t representation of bfloat16.
  uint16_t FloatToBf16(float f)
  {
      uint32_t bits;
      std::memcpy(&bits, &f, sizeof(uint32_t));
      return static_cast<uint16_t>(bits >> 16);
  }

  // Restore the uint16_t bit pattern of bfloat16 to float.
  float Bf16ToFloat(uint16_t bf16)
  {
      uint32_t bits = static_cast<uint32_t>(bf16) << 16;
      float f;
      std::memcpy(&f, &bits, sizeof(float));
      return f;
  }

  template <typename T>
  int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                      aclDataType dataType, aclTensor** tensor)
  {
      auto size = GetShapeSize(shape) * sizeof(T);
      auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
      ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

      std::vector<int64_t> strides(shape.size(), 1);
      for (int64_t i = shape.size() - 2; i >= 0; i--) {
          strides[i] = shape[i + 1] * strides[i + 1];
      }

      *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                                shape.data(), shape.size(), *deviceAddr);
      return ACL_SUCCESS;
  }

  int main()
  {
      int32_t deviceId = 0;
      aclrtStream stream;
      auto ret = Init(deviceId, &stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

      if (!CheckHardwareSupport()) {
          LOG_PRINT("\n=== Test SKIPPED (hardware not supported) ===\n");
          Finalize(deviceId, stream);
          return ACL_SUCCESS;
      }

      // token=8, head=64, dim=256: three TND inputs [T, N, D], two gate logits [T, N].
      int64_t tokenCount = 8;
      int64_t headNum = 64;
      int64_t headDim = 256;
      std::vector<int64_t> tndShape = {tokenCount, headNum, headDim};
      std::vector<int64_t> logitsShape = {tokenCount, headNum};

      void* gradMergedDeviceAddr = nullptr;
      void* globalAttnDeviceAddr = nullptr;
      void* localAttnDeviceAddr = nullptr;
      void* globalGateLogitsDeviceAddr = nullptr;
      void* localGateLogitsDeviceAddr = nullptr;
      void* gradGlobalAttnOutDeviceAddr = nullptr;
      void* gradLocalAttnOutDeviceAddr = nullptr;
      void* gradGlobalGateLogitsOutDeviceAddr = nullptr;
      void* gradLocalGateLogitsOutDeviceAddr = nullptr;

      aclTensor* gradMerged = nullptr;
      aclTensor* globalAttn = nullptr;
      aclTensor* localAttn = nullptr;
      aclTensor* globalGateLogits = nullptr;
      aclTensor* localGateLogits = nullptr;
      aclTensor* gradGlobalAttnOut = nullptr;
      aclTensor* gradLocalAttnOut = nullptr;
      aclTensor* gradGlobalGateLogitsOut = nullptr;
      aclTensor* gradLocalGateLogitsOut = nullptr;

      // Inputs are stored in BF16 (carried by uint16_t); the output host buffer is only for readback.
      std::vector<uint16_t> gradMergedHostData(GetShapeSize(tndShape), FloatToBf16(0.5f));
      std::vector<uint16_t> globalAttnHostData(GetShapeSize(tndShape), FloatToBf16(1.0f));
      std::vector<uint16_t> localAttnHostData(GetShapeSize(tndShape), FloatToBf16(0.5f));
      std::vector<uint16_t> globalGateLogitsHostData(GetShapeSize(logitsShape), FloatToBf16(0.0f));
      std::vector<uint16_t> localGateLogitsHostData(GetShapeSize(logitsShape), FloatToBf16(0.0f));
      std::vector<uint16_t> gradGlobalAttnOutHostData(GetShapeSize(tndShape), FloatToBf16(0.0f));
      std::vector<uint16_t> gradLocalAttnOutHostData(GetShapeSize(tndShape), FloatToBf16(0.0f));
      std::vector<uint16_t> gradGlobalGateLogitsOutHostData(GetShapeSize(logitsShape), FloatToBf16(0.0f));
      std::vector<uint16_t> gradLocalGateLogitsOutHostData(GetShapeSize(logitsShape), FloatToBf16(0.0f));

      ret = CreateAclTensor(gradMergedHostData, tndShape, &gradMergedDeviceAddr, ACL_BF16, &gradMerged);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      ret = CreateAclTensor(globalAttnHostData, tndShape, &globalAttnDeviceAddr, ACL_BF16, &globalAttn);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      ret = CreateAclTensor(localAttnHostData, tndShape, &localAttnDeviceAddr, ACL_BF16, &localAttn);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      ret = CreateAclTensor(globalGateLogitsHostData, logitsShape, &globalGateLogitsDeviceAddr, ACL_BF16,
                            &globalGateLogits);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      ret = CreateAclTensor(localGateLogitsHostData, logitsShape, &localGateLogitsDeviceAddr, ACL_BF16, &localGateLogits);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      ret = CreateAclTensor(gradGlobalAttnOutHostData, tndShape, &gradGlobalAttnOutDeviceAddr, ACL_BF16,
                            &gradGlobalAttnOut);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      ret = CreateAclTensor(gradLocalAttnOutHostData, tndShape, &gradLocalAttnOutDeviceAddr, ACL_BF16, &gradLocalAttnOut);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      ret = CreateAclTensor(gradGlobalGateLogitsOutHostData, logitsShape, &gradGlobalGateLogitsOutDeviceAddr, ACL_BF16,
                            &gradGlobalGateLogitsOut);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      ret = CreateAclTensor(gradLocalGateLogitsOutHostData, logitsShape, &gradLocalGateLogitsOutDeviceAddr, ACL_BF16,
                            &gradLocalGateLogitsOut);
      CHECK_RET(ret == ACL_SUCCESS, return ret);

      // input_attn_layout: currently only supports "TND".
      const char* inputAttnLayout = "TND";

      uint64_t workspaceSize = 0;
      aclOpExecutor* executor = nullptr;
      ret = aclnnClaGateBackwardGetWorkspaceSize(
          gradMerged, globalAttn, localAttn, globalGateLogits, localGateLogits, inputAttnLayout, gradGlobalAttnOut,
          gradLocalAttnOut, gradGlobalGateLogitsOut, gradLocalGateLogitsOut, &workspaceSize, &executor);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnClaGateBackwardGetWorkspaceSize failed. ERROR: %d\n", ret);
                return ret);

      void* workspaceAddr = nullptr;
      if (workspaceSize > 0) {
          ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
          CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
      }

      ret = aclnnClaGateBackward(workspaceAddr, workspaceSize, executor, stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnClaGateBackward failed. ERROR: %d\n", ret); return ret);

      ret = aclrtSynchronizeStream(stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

      auto tndSize = GetShapeSize(tndShape);
      auto logitsSize = GetShapeSize(logitsShape);
      std::vector<uint16_t> gradGlobalAttnOutData(tndSize, 0);
      std::vector<uint16_t> gradLocalAttnOutData(tndSize, 0);
      std::vector<uint16_t> gradGlobalGateLogitsOutData(logitsSize, 0);
      std::vector<uint16_t> gradLocalGateLogitsOutData(logitsSize, 0);

      ret = aclrtMemcpy(gradGlobalAttnOutData.data(), tndSize * sizeof(uint16_t), gradGlobalAttnOutDeviceAddr,
                        tndSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy gradGlobalAttnOut failed. ERROR: %d\n", ret); return ret);
      ret = aclrtMemcpy(gradLocalAttnOutData.data(), tndSize * sizeof(uint16_t), gradLocalAttnOutDeviceAddr,
                        tndSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy gradLocalAttnOut failed. ERROR: %d\n", ret); return ret);
      ret = aclrtMemcpy(gradGlobalGateLogitsOutData.data(), logitsSize * sizeof(uint16_t),
                        gradGlobalGateLogitsOutDeviceAddr, logitsSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy gradGlobalGateLogitsOut failed. ERROR: %d\n", ret); return ret);
      ret = aclrtMemcpy(gradLocalGateLogitsOutData.data(), logitsSize * sizeof(uint16_t),
                        gradLocalGateLogitsOutDeviceAddr, logitsSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy gradLocalGateLogitsOut failed. ERROR: %d\n", ret); return ret);

      for (int64_t i = 0; i < 8 && i < tndSize; i++) {
          LOG_PRINT("gradGlobalAttnOut[%ld] is: %f\n", i, static_cast<double>(Bf16ToFloat(gradGlobalAttnOutData[i])));
      }
      for (int64_t i = 0; i < 8 && i < logitsSize; i++) {
          LOG_PRINT("gradGlobalGateLogitsOut[%ld] is: %f\n", i,
                    static_cast<double>(Bf16ToFloat(gradGlobalGateLogitsOutData[i])));
      }

      aclDestroyTensor(gradMerged);
      aclDestroyTensor(globalAttn);
      aclDestroyTensor(localAttn);
      aclDestroyTensor(globalGateLogits);
      aclDestroyTensor(localGateLogits);
      aclDestroyTensor(gradGlobalAttnOut);
      aclDestroyTensor(gradLocalAttnOut);
      aclDestroyTensor(gradGlobalGateLogitsOut);
      aclDestroyTensor(gradLocalGateLogitsOut);

      aclrtFree(gradMergedDeviceAddr);
      aclrtFree(globalAttnDeviceAddr);
      aclrtFree(localAttnDeviceAddr);
      aclrtFree(globalGateLogitsDeviceAddr);
      aclrtFree(localGateLogitsDeviceAddr);
      aclrtFree(gradGlobalAttnOutDeviceAddr);
      aclrtFree(gradLocalAttnOutDeviceAddr);
      aclrtFree(gradGlobalGateLogitsOutDeviceAddr);
      aclrtFree(gradLocalGateLogitsOutDeviceAddr);

      if (workspaceSize > 0) {
          aclrtFree(workspaceAddr);
      }

      Finalize(deviceId, stream);
      return ACL_SUCCESS;
  }
  ```
