# QuantBatchMatmulV3 Tests

English | [简体中文](./README.md)

Covers INT8/INT4 integer quantization, FP8/HIF8 per-block, MXFP8/MXFP4, per-token, and double-scale paths, plus WeightNZ / ScaleNZ layouts. For the operator specification, see [README](../README_en.md).

| Directory | Content |
| --- | --- |
| [ut/op_api](ut/op_api) | Argument and boundary checks for ACLNN V3 / V4 / WeightNz |
| [ut/op_host](ut/op_host) | InferShape and tiling (arch22 / arch35 / arch92, per-group, per-tile) |
| [ut/op_kernel](ut/op_kernel) | CSV-driven Kernel UT, including arch35-specific template cases |
| [ut/op_graph](ut/op_graph) | Graph passes: fallback, transpose fusion, ZZMatMul→QBMMV3, format selection, InferShape |
| [ut/framework](ut/framework) | ONNX plugin |
| [st/arch35](st/arch35) | TTK Kernel, ACLNN, and E2E cases |
| [st/aclnnQuantMatmulV3](st/aclnnQuantMatmulV3), [V4](st/aclnnQuantMatmulV4), [WeightNz](st/aclnnQuantMatmulWeightNz) | ATK executor assets (`atk_*.json` + `executor_*.py`), loaded by the ATK framework and not part of this repository's CI |
| [st/test_scalenz_input_contract.py](st/test_scalenz_input_contract.py) | NPU system tests for WeightNZ + ScaleNZ |
| [assets/spec.py](assets/spec.py) | Golden and precision comparison for the Kernel, ACLNN, and E2E paths |

## Environment

- Linux and Ascend 950 (the ST cases live in `arch35`, i.e. `ascend950`), with matching CANN and ops-tensor/Blaze. Install the current Host/API and Kernel operator packages; see the [build and installation guide](../../../docs/en/install/build.md). Kernel UT also requires tikicpulib.
- The TTK golden requires `torch`, `ml-dtypes`, and `en-dtypes>=0.0.4` (`assets/spec.py` imports them at module level). E2E calls `torch_npu.npu_quant_matmul` and additionally requires `torch_npu`.
- The WeightNZ + ScaleNZ system tests additionally require `torch_npu` and the built custom ACLNN shared library.

## Unit Tests

Run in the root of ops-nn:

```bash
pip3 install -r tests/requirements.txt

bash build.sh -u --opapi    --ops=quant_batch_matmul_v3 --soc=ascend950
bash build.sh -u --ophost   --ops=quant_batch_matmul_v3 --soc=ascend950
bash build.sh -u --opkernel --ops=quant_batch_matmul_v3 --soc=ascend950
bash build.sh -u --opgraph  --ops=quant_batch_matmul_v3 --soc=ascend950
```

Kernel UT cases are listed in the [CSV](ut/op_kernel/test_quant_batch_matmul_v3.csv). `socVersion` and `prefix` select the template instances to instantiate (the CSV contains both `Ascend910B2` and `Dav3510` rows); `result` is the expected tiling verdict and `tilingData` is the tiling data passed to the kernel, so both must be updated when case parameters change. Two additional arch35-specific template cases are under [arch35](ut/op_kernel/arch35).

## TTK ST

| Path | Subcommand | Case file |
| --- | --- | --- |
| Kernel | `kernel` | [ttk_kernel_quant_batch_matmul_v3_st.csv](st/arch35/ttk_kernel_quant_batch_matmul_v3_st.csv) (29 cases) |
| ACLNN | `aclnn` | [ttk_aclnn_quant_batch_matmul_v3_basic_st.csv](st/arch35/ttk_aclnn_quant_batch_matmul_v3_basic_st.csv) (8 cases) |
| E2E | `e2e` | [ttk_e2e_quant_batch_matmul_v3_basic_st.csv](st/arch35/ttk_e2e_quant_batch_matmul_v3_basic_st.csv) (8 cases) |

Run in the ops-test-kit directory, for example Kernel:

```bash
cd /path/to/ops-test-kit
OP_TESTS=/path/to/ops-nn/matmul/quant_batch_matmul_v3/tests
python3 -m ttk kernel \
  -i "$OP_TESTS/st/arch35/ttk_kernel_quant_batch_matmul_v3_st.csv" \
  --plugin "$OP_TESTS/assets/spec.py" -b=release -d=false \
  --pc=16 --run 1 --task-prof false --no-memory-check
```

Replace the subcommand and CSV for the other paths:

```bash
python3 -m ttk aclnn \
  -i "$OP_TESTS/st/arch35/ttk_aclnn_quant_batch_matmul_v3_basic_st.csv" \
  --plugin "$OP_TESTS/assets/spec.py" \
  --pc=16 --run 1 --task-prof false --no-memory-check

python3 -m ttk e2e \
  -i "$OP_TESTS/st/arch35/ttk_e2e_quant_batch_matmul_v3_basic_st.csv" \
  --plugin "$OP_TESTS/assets/spec.py" \
  --pc=16 --run 1 --task-prof false --no-memory-check
```

- `-b=release` reuses the precompiled kernels from the installed operator package. A version mismatch between the package and the cases reports `BINARY_MATCH_FAILURE`; rebuild and install the current package.
- `-d=false` disables the dynamic-shape variant and runs only the static shapes declared by the cases.
- `--pc=16`, `--run 1`, `--task-prof false`, and `--no-memory-check` match CI. CI also passes `--compare close` and uses the same TestSpec comparison function.
- The CPU golden lives in `assets/spec.py`; `precision_status` in the result CSV must be `PASS`.
- To rerun a single case, pass `-t <testcase_name>`, e.g. `-t qbmm_BB_case0001`.
- CI does not pass `--seed`. To reproduce a specific run, record and reuse its `--seed`; different seeds generate different inputs and may lead to different verdicts.

### Case Configuration

- Kernel: `input_shapes` is the physical shape and `input_ori_shapes` is the logical shape; `input_formats` / `input_ori_formats` describe NZ (`FRACTAL_NZ`). In `attributes`:
  - `dtype` is the CANN enum of the output dtype (e.g. `1` is DT_FLOAT16) and matches `output_dtypes`;
  - `transpose_x1` / `transpose_x2` are the transpose flags;
  - `group_size` is encoded as `(gsM << 32) | (gsN << 16) | gsK`, e.g. `549764202624` means `128/128/128` and `4295032864` means `1/1/32`.
- ACLNN: `tensor_view_shapes` holds the logical shapes and `output_tensor_indexes` points to `out`; the output dtype comes from the `out` tensor dtype and has no separate attribute. The attribute names are `transposeX1` / `transposeX2` / `groupSize`.
- E2E: `api_name` is `torch_npu.npu_quant_matmul` and the tensor order is `x1,x2,scale,offset,pertoken_scale,bias`. `output_dtype`, `scale_dtype`, and `pertoken_scale_dtype` are torch ScalarType values (`1`=int8, `3`=int32, `5`=float16, `6`=float32, `15`=bfloat16), not CANN enums. FP4 uses a `uint8` carrier with `x1_dtype=x2_dtype=296`.
- uint64 scale: the low 32 bits hold the deq scale (only the upper 19 bits are significant); INT8 output additionally stores a 9-bit offset starting at bit37 and sets bit46. `customize_inputs` regenerates sane values so random inputs cannot land on illegal encodings.
- WeightNZ / ScaleNZ: in Kernel cases the MX scale is described as `FRACTAL_NZ`, its storage shape is `(..., N1, Kg, 16, 2)` and its logical shape ends with `(Kg, N, 2)`; `assets/spec.py` performs the unpacking (`scale_nz_to_nd` / `aclnn_mx_nz_to_nd`).
- `__spec__` in `assets/spec.py` registers six entries for Kernel (`quant_batch_matmul_v3`), `aclnnQuantMatmulV3`, `aclnnQuantMatmulV4`, `aclnnQuantMatmulV5`, `aclnnQuantMatmulWeightNz`, and `torch_npu.npu_quant_matmul`. Register the corresponding TestSpec class here when adding an API.

## NPU System Tests (WeightNZ + ScaleNZ)

[test_scalenz_input_contract.py](st/test_scalenz_input_contract.py) covers the WeightNZ + ScaleNZ input contract over three paths: eager, direct ACLNN, and ACLNN Graph. [test_scalenz_failure_propagation.py](st/test_scalenz_failure_propagation.py) checks the rejection paths for illegal inputs, and [scalenz_test_utils.py](st/scalenz_test_utils.py) provides the error classification.

Run one path per process:

```bash
cd matmul/quant_batch_matmul_v3/tests/st
QBMM_CUSTOM_OPAPI=/path/to/libcustom_opapi.so \
python3 test_scalenz_input_contract.py --mode direct --smoke
```

- `--mode {eager,direct,aclnn_graph}`: `eager` uses the torch frontend, while `direct` and `aclnn_graph` call ACLNN directly.
- `QBMM_CUSTOM_OPAPI`: the built custom ACLNN shared library; when set, the test verifies that the APIs resolve to this library.
- `QBMM_DESCRIPTOR_PROBE`: `scalenz_descriptor_snapshot.cpp` built against this package's opdev headers and libraries, used for the descriptor-immutability check; `direct` / `aclnn_graph` fail without it.
- `QBMM_TEST_OP_PLUGIN`: loads an additional torch operator plugin when needed.
- `QBMM_TEST_OUTPUT_DTYPE`: `fp32` (default), `fp16`, or `bf16`, reusing the same interface matrix.

## Golden and Precision

- The CPU golden computes the expected values and `TestSpec.compare` checks the outputs. Floating-point outputs use a relative tolerance and a maximum mismatch fraction of `0.001` each. Integer outputs must match element by element.
- The absolute tolerance comes from the CSV field `absolute_precision` and defaults to `1e-8`. If `--compare` is omitted, the TestSpec selects `isclose` for floating-point outputs to use the same golden input precision as CI.
- The Kernel golden computes the expected result based on the output data type. For `int32`, it returns the accumulated result directly. For `int8`, it calls `compute_requant` to apply the scale and optional offset. Floating-point outputs use per-tensor, per-channel, per-block, or MX scaling. `determine_quant_mode` selects the quantization mode based on the scale data type, rank, `group_size`, and transpose flags.
- ACLNN and E2E reuse the same Kernel golden and only perform argument mapping and NZ→ND conversion, so all three paths share one numerical definition.
