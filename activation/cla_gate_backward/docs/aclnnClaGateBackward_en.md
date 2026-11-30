# aclnnClaGateBackward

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

## Description

- API functions: A fused operator that computes the backward gradient of the CLA (Cross-Layer Attention) gate merge. The upstream gradient `G = ∂L/∂O`, the two original Attention outputs `O_g`/`O_l`, and the two gate logits `z_g`/`z_l` are taken as input, and four gradients are computed and returned in one call: the two Attention output gradients (`dO_g`, `dO_l`) and the two gate logits gradients (`dz_g`, `dz_l`). This API does not quantize gradients. The outputs keep the input precision (BF16/FP16), and no FP8 gradients are generated. The backward operator does not accept the forward Sigmoid intermediate results. `s_g`/`s_l` are recomputed inside the operator.

- Computation formula:

  Let `T` be the number of tokens on the current rank, `N` the number of Attention heads, and `D` the value head dimension.

  **Stage 1: Sigmoid recomputation (recomputed inside the operator, FP32 domain)**

  - Two head-wise Sigmoid gates and their derivative terms (`z_g` and `z_l` are the two gate logits):

    $$
    s\_g = \sigma(z\_g), \qquad s\_l = \sigma(z\_l), \qquad \sigma(x) = \frac{1}{1 + e^{-x}}
    $$

  **Stage 2: Attention output gradients (element-wise chain rule, `s_g`/`s_l` broadcast along the D axis)**

  $$
  dO\_g = G \odot s\_g, \qquad dO\_l = G \odot s\_l
  $$

  **Stage 3: Gate logits gradients (chain rule + Sigmoid derivative; `sum_d` reduces only along the head dimension D, not across tokens or heads)**

  $$
  dz\_g = \left( \sum_{d=0}^{D-1} G \odot O\_g \right) \odot s\_g \odot (1 - s\_g), \qquad
  dz\_l = \left( \sum_{d=0}^{D-1} G \odot O\_l \right) \odot s\_l \odot (1 - s\_l)
  $$

  - The products `G⊙O_g`/`G⊙O_l` and the reduction along D are all completed in the FP32 domain (within one pass, without extra memory round trips) to reduce the accumulated reduction error.
  - There is no division/exponent overflow path. NaN/Inf inputs propagate according to the IEEE semantics (no special protection is required).

## Prototype

Each operator is a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnClaGateBackwardGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation process, and then call the "aclnnClaGateBackward" API to execute the computation.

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
      <th>Instructions</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Shape</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>gradMerged (aclTensor*)</td>
      <td>Input</td>
      <td>Gradient propagated back from the output projection to the gate merge, which is G in the formula.</td>
      <td><ul><li>shape=[T, N, D], where D supports only 128 or 256.</li><li>Empty tensors are not supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>globalAttn (aclTensor*)</td>
      <td>Input</td>
      <td>Attention output of the forward Global/CLA branch, which is O_g in the formula.</td>
      <td><ul><li>The shape is the same as that of gradMerged, which is [T, N, D].</li><li>The data type is the same as that of gradMerged.</li><li>Empty tensors are not supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>localAttn (aclTensor*)</td>
      <td>Input</td>
      <td>Attention output of the forward Local/SWA branch, which is O_l in the formula.</td>
      <td><ul><li>The shape is the same as that of gradMerged, which is [T, N, D].</li><li>The data type is the same as that of gradMerged.</li><li>Empty tensors are not supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>globalGateLogits (aclTensor*)</td>
      <td>Input</td>
      <td>Forward global gate logits, which is z_g in the formula.</td>
      <td><ul><li>shape=[T, N], where T and N are consistent with gradMerged.</li><li>The data type is the same as that of gradMerged.</li><li>Empty tensors are not supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>localGateLogits (aclTensor*)</td>
      <td>Input</td>
      <td>Forward local gate logits, which is z_l in the formula.</td>
      <td><ul><li>The shape is the same as that of globalGateLogits, which is [T, N].</li><li>The data type is the same as that of gradMerged.</li><li>Empty tensors are not supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>inputAttnLayout (const char*)</td>
      <td>Input</td>
      <td>Layout format string of the input tensors.</td>
      <td><ul><li>Currently, only "TND" is supported.</li><li>The default value is "TND". When a null pointer is passed, the default value is used.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradGlobalAttnOut (aclTensor*)</td>
      <td>Output</td>
      <td>Gradient of the Global Attention branch, which is dO_g in the formula.</td>
      <td><ul><li>shape=[T, N, D], the same as globalAttn.</li><li>The data type is the same as that of globalAttn.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradLocalAttnOut (aclTensor*)</td>
      <td>Output</td>
      <td>Gradient of the Local Attention branch, which is dO_l in the formula.</td>
      <td><ul><li>shape=[T, N, D], the same as localAttn.</li><li>The data type is the same as that of localAttn.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradGlobalGateLogitsOut (aclTensor*)</td>
      <td>Output</td>
      <td>Gradient of the global gate logits, which is dz_g in the formula.</td>
      <td><ul><li>shape=[T, N], the same as globalGateLogits.</li><li>The data type is the same as that of globalGateLogits.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradLocalGateLogitsOut (aclTensor*)</td>
      <td>Output</td>
      <td>Gradient of the local gate logits, which is dz_l in the formula.</td>
      <td><ul><li>shape=[T, N], the same as localGateLogits.</li><li>The data type is the same as that of localGateLogits.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be requested on the Device.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **Return value**

  aclnnStatus: the return status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API completes the following input validation and reports an error in the following scenarios:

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
      <td>A null pointer exists in gradMerged, globalAttn, localAttn, globalGateLogits, localGateLogits, gradGlobalAttnOut, gradLocalAttnOut, gradGlobalGateLogitsOut, or gradLocalGateLogitsOut.</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>The data type of one of the five inputs is outside the supported range.</td>
    </tr>
    <tr>
      <td>The data types of the five inputs are inconsistent, or the data type of one of the four outputs is inconsistent with the corresponding input.</td>
    </tr>
    <tr>
      <td>The shape dimension of gradMerged, globalAttn, localAttn, globalGateLogits, or localGateLogits does not meet the requirements, or the shapes of inputs of the same type are inconsistent, or the shape of one of the four outputs is inconsistent with the corresponding input.</td>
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
      <td>Memory address of the workspace requested on the Device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size requested on the Device, obtained from the first-phase API aclnnClaGateBackwardGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the execution task.</td>
    </tr>
  </tbody></table>

- **Return value**

  aclnnStatus: the return status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation: aclnnClaGateBackward is a deterministic implementation by default.

## Examples

The example code is as follows for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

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

  // Convert a float to the uint16_t representation of bfloat16.
  uint16_t FloatToBf16(float f)
  {
      uint32_t bits;
      std::memcpy(&bits, &f, sizeof(uint32_t));
      return static_cast<uint16_t>(bits >> 16);
  }

  // Restore the uint16_t bit pattern of bfloat16 to a float.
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

      // token=8, head=64, dim=256: three TND inputs [T, N, D] and two gate logits [T, N].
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

      // The inputs are stored in BF16 (carried by uint16_t). The output host buffers are used only for readback.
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

      // input_attn_layout: currently, only "TND" is supported.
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
