# aclnnGemmSymm

## Applicable Products

<!-- npu="960" id12 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id12 -->
<!-- npu="950" id10 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id10 -->
<!-- npu="A3" id1 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 products</term>: Not supported
<!-- end id2 -->
<!-- npu="310b" id3 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Not supported
<!-- end id5 -->

## Function

- Description: isInplace selects one of two symmetric-matrix multiply modes on the same aclnn interface.
  - isInplace = false (output-symmetric): computes α × (A @ B) + β × C and writes the result to an independent output Y. The caller must ensure that A @ B is symmetric after applying `transposeA` and `transposeB`; when β is nonzero, C must also be symmetric. The result is guaranteed only for inputs that satisfy these conditions. The kernel writes the full symmetric matrix. It stores each diagonal tile once and uses the same product for an off-diagonal tile at (m, n) and its mirror at (n, m).
  - isInplace = true (default, input-symmetric, corresponds to cublas symm): side determines which operand is the symmetric matrix. With side="left" (default), a is the symmetric matrix (only the fillMode triangle including the diagonal is valid; the mirrored triangle may hold arbitrary data) and b is dense, computing C_out = α × (A_sym @ B) + β × C; with side="right" (temporarily not supported), b is the symmetric matrix (only the fillMode triangle including the diagonal is valid; the mirrored triangle may hold arbitrary data) and a is dense, computing C_out = α × (A @ B_sym) + β × C. The result is written back into c in place; the aclnn output y must be nullptr.
<!-- npu="950" id13 -->
- <term>Ascend 950PR&950DT products</term>: Supports inplace and non-inplace modes.
<!-- end id13 -->
<!-- npu="960" id17 -->
- <term>Ascend 960DT products</term>: Supports inplace mode only.
<!-- end id17 -->
- Formula:
  - isInplace = false (transposeA and transposeB are both false; a is (…, m, k) and b is (…, k, m), rank 2 or rank 3 with one batch axis):

    $$
    Y = \alpha \times (A @ B) + \beta \times C
    $$

    When transposeA is true, a is stored as (…, k, m). When transposeB is true, b is stored as (…, m, k). The transpose flags change only the input layout. The output is always (…, m, m).

  - isInplace = true (rank 2 to 6 with leading batch axes; y must be nullptr):

    - side="left" (default; a is the symmetric matrix, b is dense):

      $$
      C_{\mathrm{out}} = \alpha \times (A_{\mathrm{sym}} @ B) + \beta \times C
      $$

    - side="right" (temporarily not supported; b is the symmetric matrix, a is dense):

      $$
      C_{\mathrm{out}} = \alpha \times (A @ B_{\mathrm{sym}}) + \beta \times C
      $$

    side supports only "left" ("right" is temporarily not supported); when transposeB is true, b is stored as (…, n, m) (interpreted as (…, m, n)); fillMode is "up"/"low" and selects the valid upper/lower triangle of the symmetric matrix (a for side="left", b for side="right").

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). Call aclnnGemmSymmGetWorkspaceSize first to obtain the workspace size and the executor that contains the computation flow, and then call aclnnGemmSymm to run the computation.

```cpp
aclnnStatus aclnnGemmSymmGetWorkspaceSize(
  const aclTensor *a,
  const aclTensor *b,
  const aclTensor *c,
  aclTensor       *y,
  const aclScalar *alphaOptional,
  const aclScalar *betaOptional,
  bool            transposeA,
  bool            transposeB,
  bool            isInplace,
  const char      *fillMode,
  const char      *side,
  int8_t          cubeMathType,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnGemmSymm(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnGemmSymmGetWorkspaceSize

- **Parameters**:
  <table style="undefined;table-layout: fixed; width: 1508px"><colgroup>
  <col style="width: 151px">
  <col style="width: 121px">
  <col style="width: 301px">
  <col style="width: 331px">
  <col style="width: 237px">
  <col style="width: 111px">
  <col style="width: 111px">
  <col style="width: 145px">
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
      <td>a</td>
      <td>Input</td>
      <td>Left matrix in the formula, A.</td>
      <td><ul><li>FLOAT16 or BFLOAT16; FLOAT32 is supported only when isInplace = true (HF32 compute, fp32 accumulate/output). a, b, c, and y must use the same type.</li>
      <li>non-inplace: shape is (…, m, k) when transposeA is false, and (…, k, m) when transposeA is true; inplace: symmetric matrix when side="left" (only the fillMode triangle valid), dense matrix when side="right" (temporarily not supported); transposeA is ignored.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32 (inplace only, HF32)</td>
      <td>ND</td>
      <td>2–3 (non-inplace); 2–6 (inplace)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>b</td>
      <td>Input</td>
      <td>Right matrix in the formula, B.</td>
      <td><ul><li>The data type and rank match a.</li>
      <li>non-inplace: shape is (…, k, m) when transposeB is false, and (…, m, k) when transposeB is true; batch axes match a.</li>
      <li>inplace: dense matrix when side="left", symmetric matrix when side="right" (only the fillMode triangle valid; temporarily not supported); stored transposed when transposeB is true; leading batch axes match a.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32 (inplace only, HF32)</td>
      <td>ND</td>
      <td>2–3 (non-inplace); 2–6 (inplace)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>c</td>
      <td>Input/Output</td>
      <td>Residual matrix in the formula, C. Input in non-inplace mode; in/out buffer in inplace mode.</td>
      <td><ul><li>non-inplace: optional; required when β is not 0 with shape (…, m, m) and batch axis matching a; may be nullptr when β is 0 (C is not read).</li>
      <li>inplace: required with shape (…, m, n) and leading batch axes matching a; the result is written back into c in place.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32 (inplace only, HF32)</td>
      <td>ND</td>
      <td>2–3 (non-inplace); 2–6 (inplace)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Result in the formula, Y.</td>
      <td>non-inplace: shape is (…, m, m); rank and batch axis match a; the result is written to y (c is not updated). inplace: must be nullptr (the result is written back into c in place).</td>
      <td>FLOAT16, BFLOAT16, FLOAT32 (inplace only, HF32)</td>
      <td>ND</td>
      <td>2–3 (non-inplace); nullptr for inplace</td>
      <td>√</td>
    </tr>
    <tr>
      <td>alphaOptional(α)</td>
      <td>Input</td>
      <td>α in the formula.</td>
      <td>Defaults to 1.0 when nullptr. When α is 0, the matmul is skipped and the output is β × C.</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>betaOptional(β)</td>
      <td>Input</td>
      <td>β in the formula.</td>
      <td>Defaults to 1.0 when nullptr. c is required in that case.</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>transposeA</td>
      <td>Input</td>
      <td>Whether to interpret a as transposed storage.</td>
      <td>non-inplace: when true, a is stored as (…, k, m); inplace: ignored.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>transposeB</td>
      <td>Input</td>
      <td>Whether to interpret b as transposed storage.</td>
      <td>non-inplace: when true, b is stored as (…, m, k); inplace: when true, b is stored as (…, n, m) and interpreted as (…, m, n).</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>isInplace</td>
      <td>Input</td>
      <td>Whether to accumulate in place.</td>
      <td>false (output-symmetric/non-inplace mode) or true (input-symmetric/inplace mode, updates C in place).</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>fillMode</td>
      <td>Input</td>
      <td>Triangle mode.</td>
      <td>Only "full" is supported when isInplace = false; when isInplace = true, "up"/"low" (default "up") selects the valid triangle of the symmetric matrix (a for side="left", b for side="right").</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>side</td>
      <td>Input</td>
      <td>Position of the symmetric matrix.</td>
      <td>Only "out" is supported when isInplace = false; when isInplace = true, "left" (default) means a is symmetric (A_sym @ B), and "right" means b is symmetric (A @ B_sym, temporarily not supported).</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cubeMathType</td>
      <td>Input</td>
      <td>Selects the accumulator precision after the cube.</td>
      <td>4 keeps the fp32 accumulator through Fixpipe and casts to the input type after the vector add. It takes effect only when C is passed and beta is not 0. With no x3 it matches 0, 1, 2, and 3, which cast to fp16 or bf16 in Fixpipe. For inplace, float16/bfloat16 ignore this value (keep the input dtype), while float32 accepts only 1 or 3 (HF32 compute, fp32 accumulate/output) and rejects other values.</td>
      <td>INT8</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Output</td>
      <td>Returns the workspace size to allocate on the device.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Output</td>
      <td>Returns the operator executor, which contains the computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **Return value**:

  aclnnStatus: status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API validates the inputs and reports an error in the following cases:
  <table style="undefined;table-layout: fixed; width: 809px"><colgroup>
  <col style="width: 257px">
  <col style="width: 121px">
  <col style="width: 431px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Value</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_NULLPTR</td>
      <td rowspan="2">161001</td>
      <td>a or b is a null pointer, or y is a null pointer when isInplace = false.</td>
    </tr>
    <tr>
      <td>c is a null pointer when isInplace = false and β is not 0.</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>The data type is not FLOAT16/BFLOAT16 (or FLOAT32 when isInplace = true), a, b, c, and y do not share one data type, or the data format is not supported.</td>
    </tr>
    <tr>
      <td>The rank is outside [2, 6] (isInplace = false supports only rank 2 or 3), or the ranks of a, b, y, and a provided c do not match.</td>
    </tr>
    <tr>
      <td>m, k, or batch is outside its valid range, or the shape of b, c, or y does not match a.</td>
    </tr>
    <tr>
      <td>isInplace is false and fillMode is not "full", or isInplace is true and fillMode is not "up"/"low".</td>
    </tr>
    <tr>
      <td>isInplace is false and side is not "out", or isInplace is true and side is not "left" ("right" is temporarily not supported), or isInplace is true and y is not nullptr, or c is nullptr.</td>
    </tr>
    <tr>
      <td>cubeMathType is outside 0 to 4, or the inputs are FLOAT32 with isInplace = true and cubeMathType is not 1 or 3.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>The current product does not support this API.</td>
    </tr>
  </tbody>
  </table>

## aclnnGemmSymm

- **Parameters**:

  <div style="overflow-x: auto;">
  <table style="undefined;table-layout: fixed; width: 1030px"><colgroup>
  <col style="width: 250px">
  <col style="width: 130px">
  <col style="width: 650px">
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
      <td>Address of the workspace memory allocated on the device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Size of the workspace allocated on the device, obtained from aclnnGemmSymmGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Operator executor, which contains the computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream on which the task runs.</td>
    </tr>
  </tbody>
  </table>
  </div>

- **Return value**:

  aclnnStatus: status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Determinism:

  <!-- npu="950" id11 -->
  - <term>Ascend 950PR&950DT products</term>: aclnnGemmSymm is deterministic by default. In non-inplace mode, each output element is written from a single cube product; a diagonal tile is stored once, and both stores of an off-diagonal tile use the same product. In inplace mode, each output element is accumulated by a single Mmad chain in a fixed order and written back to c in place.
  <!-- end id11 -->
  <!-- npu="960" id18 -->
  - <term>Ascend 960DT products</term>: aclnnGemmSymm is deterministic by default. In inplace mode, each output element is accumulated by a single Mmad chain in a fixed order and written back to c in place.
  <!-- end id18 -->

- non-inplace mode: the range of m is `[1, INT32_MAX]`; the range of k and batch is `[0, INT32_MAX]` (`INT32_MAX` is the maximum signed 32-bit integer value). When k is 0 or α is 0, the matmul is skipped and the output is β × C; if β is also 0, the output is all zeros. For rank-3 inputs with `batch=0` and otherwise valid parameters, y is an empty tensor of shape `[0, m, m]` and the matmul is skipped.
- inplace mode: the range of m and n is `[0, INT32_MAX]`, and the product of all batch axes must not exceed INT32_MAX.
- inplace short-circuit paths (cf. aclnnGemmSyrk):
  - m, n, or the batch product equal to 0 is an empty-tensor no-op (returns without launching the kernel);
  - when α is 0 the matrix product is skipped and the output is β × C (β of 0 yields all zeros without reading C);
  - when β is 0 C is not read (NaN/Inf in C does not propagate).

## Sample

The following sample is for reference only. For the compilation and running process, see [Compilation and Running Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_gemm_symm.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

float Bf16ToFloat(uint16_t h) {
  uint32_t bits = static_cast<uint32_t>(h) << 16;
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // Y = 1 * (A @ B). A is (4, 2) of ones, B is (2, 4) of ones, beta is 0, and c is omitted. The result is all twos.
  std::vector<int64_t> aShape = {4, 2};
  std::vector<int64_t> bShape = {2, 4};
  std::vector<int64_t> yShape = {4, 4};
  void* aDeviceAddr = nullptr;
  void* bDeviceAddr = nullptr;
  void* yDeviceAddr = nullptr;
  aclTensor* a = nullptr;
  aclTensor* b = nullptr;
  aclTensor* y = nullptr;
  std::vector<uint16_t> aHostData(GetShapeSize(aShape), 0x3f80); // bf16 1.0
  std::vector<uint16_t> bHostData(GetShapeSize(bShape), 0x3f80);
  std::vector<uint16_t> yHostData(GetShapeSize(yShape), 0);
  ret = CreateAclTensor(aHostData, aShape, &aDeviceAddr, aclDataType::ACL_BF16, &a);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(bHostData, bShape, &bDeviceAddr, aclDataType::ACL_BF16, &b);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_BF16, &y);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  float alphaValue = 1.0f;
  float betaValue = 0.0f;
  aclScalar* alpha = aclCreateScalar(&alphaValue, aclDataType::ACL_FLOAT);
  aclScalar* beta = aclCreateScalar(&betaValue, aclDataType::ACL_FLOAT);
  CHECK_RET(alpha != nullptr && beta != nullptr, return ACL_ERROR_INTERNAL_ERROR);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnGemmSymmGetWorkspaceSize(a, b, nullptr, y, alpha, beta, false, false, false, "full", "out", 0,
                                      &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGemmSymmGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  ret = aclnnGemmSymm(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGemmSymm failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  auto size = GetShapeSize(yShape);
  std::vector<uint16_t> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), yDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    float diff = std::fabs(Bf16ToFloat(resultData[i]) - 2.0f);
    CHECK_RET(diff < 1e-2f, LOG_PRINT("result[%ld] is: %f, expected 2.0\n", i, Bf16ToFloat(resultData[i]));
              return ACL_ERROR_FAILURE);
  }
  LOG_PRINT("aclnnGemmSymm result check: PASS\n");

  aclDestroyTensor(a);
  aclDestroyTensor(b);
  aclDestroyTensor(y);
  aclDestroyScalar(alpha);
  aclDestroyScalar(beta);
  aclrtFree(aDeviceAddr);
  aclrtFree(bDeviceAddr);
  aclrtFree(yDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```

### inplace mode example

With `isInplace = true`, only the `fillMode` triangle of `a` is valid,
`b`/`c` are dense `(…, m, n)`, and the result is written back into `c` in place (the aclnn output `y` must be
`nullptr`). Reusing the `Init / CreateAclTensor / GetShapeSize` helpers above, the only differences from the
non-inplace example are the input construction (`a` uses only the fillMode triangle, `c` is the in/out buffer, `y` is nullptr) and
the call arguments:

```cpp
int RunInplaceExample() {
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // a: (4, 4) symmetric (only fillMode="up" triangle valid); b: (4, 3); c is the in/out (4, 3) buffer; y is nullptr.
  std::vector<int64_t> aShape = {4, 4};
  std::vector<int64_t> bShape = {4, 3};
  std::vector<int64_t> cnShape = {4, 3};
  void* aDeviceAddr = nullptr;
  void* bDeviceAddr = nullptr;
  void* cDeviceAddr = nullptr; // C is the in/out buffer (updated in place)
  aclTensor* a = nullptr;
  aclTensor* b = nullptr;
  aclTensor* c = nullptr;
  std::vector<uint16_t> aHostData(GetShapeSize(aShape), 0x3f80); // bf16 1.0
  std::vector<uint16_t> bHostData(GetShapeSize(bShape), 0x3f80);
  std::vector<uint16_t> cHostData(GetShapeSize(cnShape), 0);    // beta term starts at 0
  ret = CreateAclTensor(aHostData, aShape, &aDeviceAddr, aclDataType::ACL_BF16, &a);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(bHostData, bShape, &bDeviceAddr, aclDataType::ACL_BF16, &b);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cHostData, cnShape, &cDeviceAddr, aclDataType::ACL_BF16, &c);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  float alphaValue = 1.0f;
  float betaValue = 1.0f;
  aclScalar* alpha = aclCreateScalar(&alphaValue, aclDataType::ACL_FLOAT);
  aclScalar* beta = aclCreateScalar(&betaValue, aclDataType::ACL_FLOAT);
  CHECK_RET(alpha != nullptr && beta != nullptr, return ACL_ERROR_INTERNAL_ERROR);

  // inplace arguments: isInplace=true, fillMode="up", side="left", transpose not blocked; y=nullptr (write back to c).
  // 16-bit types use cubeMathType=0 (keep dtype); for FLOAT32 inputs cubeMathType MUST be 1 or 3 (HF32).
  int8_t cubeMathType = 0;
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnGemmSymmGetWorkspaceSize(a, b, c, nullptr, alpha, beta, /*transposeA=*/false, /*transposeB=*/false,
                                      /*isInplace=*/true, /*fillMode=*/"up", /*side=*/"left", cubeMathType,
                                      &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed: %d\n", ret); return ret);
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
  }
  ret = aclnnGemmSymm(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGemmSymm failed: %d\n", ret); return ret);
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // The result is written back to C in place (result comparison omitted; see the device->host copy logic in the full example).
  aclDestroyTensor(a);
  aclDestroyTensor(b);
  aclDestroyTensor(c);
  aclDestroyScalar(alpha);
  aclDestroyScalar(beta);
  aclrtFree(aDeviceAddr);
  aclrtFree(bDeviceAddr);
  aclrtFree(cDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```

> **inplace note**: inplace writes the result back into `c`; the aclnn output `y` must be `nullptr` (the old
> `c == y` alias requirement is gone). The aclnn-level call is `examples/arch35/test_aclnn_gemm_symm_inplace.cpp`
> (y passed as nullptr, result written back into c); numerics are covered by the kernel-mode ST.
