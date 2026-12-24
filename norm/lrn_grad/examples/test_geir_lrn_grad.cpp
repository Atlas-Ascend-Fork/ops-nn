/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_geir_lrn_grad.cpp
 * \brief LRNGrad GE graph call example (on-device verification in graph mode).
 *
 * Builds a single-operator graph grads/x/y -> LRNGrad -> z covering both dtype combinations fp32/fp16
 * (one kernel binary each) and several depth_radius buckets. The golden is computed on the host with the
 * float64 formula from the data actually fed into the graph (finalized by dtype) and compared with the device
 * output by absErr <= ABS_TOL + relTol * |golden|.
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"
#include "array_ops.h"
#include "../op_graph/lrn_grad_proto.h"

#define FAILED (-1)
#define SUCCESS 0

using namespace ge;
using std::string;
using std::vector;

namespace {
// may_alias alias types: bit-level reinterpret_cast without violating the strict aliasing rule
using FloatAlias = float __attribute__((may_alias));
using Uint32Alias = uint32_t __attribute__((may_alias));

std::string GetGeError()
{
    const AscendString errorMessage = GEGetErrorMsgV2();
    return errorMessage.GetString() == nullptr ? "" : errorMessage.GetString();
}

class GeRuntimeGuard {
public:
    explicit GeRuntimeGuard(const std::map<AscendString, AscendString>& options) : ret_(ge::GEInitialize(options)) {}

    ~GeRuntimeGuard()
    {
        if (ret_ == SUCCESS) {
            ge::GEFinalize();
        }
    }

    GeRuntimeGuard(const GeRuntimeGuard&) = delete;
    GeRuntimeGuard& operator=(const GeRuntimeGuard&) = delete;

    bool Initialized() const { return ret_ == SUCCESS; }

private:
    Status ret_;
};

uint32_t GetDataTypeSize(DataType dt) { return (dt == DT_FLOAT16) ? 2U : 4U; }

constexpr uint32_t kF32SignShift = 31;
constexpr int32_t kF32ExpBias = 127;
constexpr uint32_t kF32ExpShift = 23;
constexpr uint32_t kF32ExpMask = 0xff;
constexpr uint32_t kF32MantMask = 0x7fffff;
constexpr uint32_t kF32ImplicitBit = 0x800000;
constexpr uint32_t kF32InfBits = 0x7f800000; // all exponent bits 1 and all mantissa bits 0
constexpr uint32_t kF16SignShift = 15;
constexpr int32_t kF16ExpBias = 15;
constexpr uint32_t kF16ExpShift = 10;
constexpr uint32_t kF16ExpMask = 0x1f; // all exponent bits 1 means inf / nan
constexpr uint32_t kF16MantMask = 0x3ff;
constexpr uint32_t kF16SignMask = 0x8000;
constexpr uint32_t kF16InfBits = 0x7c00;   // all exponent bits 1 and all mantissa bits 0
constexpr uint32_t kF16SubnormalBits = 24; // the smallest fp16 subnormal is 2^-24
constexpr uint32_t kMantShift = kF32ExpShift - kF16ExpShift;
constexpr int32_t kExpBiasDiff = kF32ExpBias - kF16ExpBias;
// binary32 exponent thresholds of the truncating conversion: |v| < 2^-25 (half of the smallest subnormal) always
// becomes 0; values below the smallest fp16 normal 2^-14 fall into the subnormal range; [2^15, 2^16) is the last
// fp16 binade and anything larger saturates to inf
constexpr uint32_t kF32ExpFlushToZero = kF32ExpBias - (kF16SubnormalBits + 1);
constexpr uint32_t kF32ExpFp16MinNormal = kF32ExpBias - (kF16ExpBias - 1);
constexpr uint32_t kF32ExpFp16Max = kF32ExpBias + kF16ExpBias;

// float -> fp16 bit pattern (uint16_t), truncating the mantissa and handling subnormals and saturation
vector<uint16_t> Fp32ToFp16(const vector<float>& src)
{
    vector<uint16_t> dst(src.size());
    for (size_t i = 0; i < src.size(); i++) {
        const uint32_t raw = *reinterpret_cast<const Uint32Alias*>(&src[i]);
        const uint16_t sign = static_cast<uint16_t>((raw >> (kF32SignShift - kF16SignShift)) & kF16SignMask);
        const uint32_t exp = (raw >> kF32ExpShift) & kF32ExpMask;
        const uint32_t mant = raw & kF32MantMask;
        if (exp < kF32ExpFlushToZero) {
            dst[i] = sign; // |v| < 2^-25: always 0 after truncation
        } else if (exp < kF32ExpFp16MinNormal) {
            // subnormal: m16 = (implicit bit | mant) >> (126 - exp); one more shift per exponent step down
            const uint32_t shift = static_cast<uint32_t>(kF32ExpBias - 1) - exp;
            dst[i] = sign | static_cast<uint16_t>((mant | kF32ImplicitBit) >> shift);
        } else if (exp > kF32ExpFp16Max) {
            dst[i] = sign | static_cast<uint16_t>(kF16InfBits); // |v| >= 2^16: saturates to inf
        } else {
            const uint32_t exp16 = (exp - static_cast<uint32_t>(kExpBiasDiff)) << kF16ExpShift;
            dst[i] = sign | static_cast<uint16_t>(exp16) | static_cast<uint16_t>(mant >> kMantShift);
        }
    }
    return dst;
}

float Fp16ToFp32(uint16_t fp16Bits)
{
    const uint32_t sign = (fp16Bits >> kF16SignShift) & 1U;
    const uint32_t exp = (fp16Bits >> kF16ExpShift) & kF16ExpMask;
    const uint32_t mant = fp16Bits & kF16MantMask;
    const uint32_t mant32 = mant << kMantShift;
    if (exp == 0U) {
        // subnormal/zero: first assemble a float subnormal by bits (mantissa field mant << 13, i.e. mant*2^-136),
        // then scale by 2^(136 - 24) = 2^112 back to mant*2^-24; ldexp is exact for scaling by a power of 2
        const uint32_t subBits = (sign << kF32SignShift) | mant32;
        const float sub = *reinterpret_cast<const FloatAlias*>(&subBits);
        const int restoreExp = (kF32ExpBias - 1 + static_cast<int32_t>(kF32ExpShift)) -
                               static_cast<int32_t>(kMantShift) - static_cast<int32_t>(kF16SubnormalBits);
        return std::ldexp(sub, restoreExp);
    }
    uint32_t f32 = (sign << kF32SignShift) | mant32;
    if (exp == kF16ExpMask) {
        f32 |= kF32InfBits; // inf / nan
    } else {
        f32 |= (exp + static_cast<uint32_t>(kExpBiasDiff)) << kF32ExpShift;
    }
    return *reinterpret_cast<FloatAlias*>(&f32);
}

template <typename T>
vector<uint8_t> ToBytes(const vector<T>& src)
{
    const uint8_t* first = reinterpret_cast<const uint8_t*>(src.data());
    return vector<uint8_t>(first, first + src.size() * sizeof(T));
}

// Absolute tolerance: the device computes in fp32, and the rounding error of strongly cancelling elements (two
// terms of ~1e-2 leaving ~1e-5) scales with the magnitude of the large terms involved (~10 ulp x 0.02 ~= 2e-9),
// plus fp16 output quantization (< 3e-8); 1e-6 covers both and is far below the typical output magnitude.
// The relative tolerance relTol is given per dtype
constexpr double ABS_TOL = 1e-6;

// Finalizes the generated data by the input dtype: fp16 is truncated to fp16 bit patterns and float is narrowed.
// The byte buffer is exactly what is fed into the graph; the returned double view of the same data is what the
// golden uses (golden and kernel consume the same data)
vector<double> MakeInput(DataType dtype, const vector<double>& src, vector<uint8_t>& bytes)
{
    const vector<float> srcF(src.begin(), src.end());
    if (dtype == DT_FLOAT16) {
        const vector<uint16_t> bits = Fp32ToFp16(srcF);
        bytes = ToBytes(bits);
        vector<double> view(bits.size());
        for (size_t i = 0; i < bits.size(); i++) {
            view[i] = static_cast<double>(Fp16ToFp32(bits[i]));
        }
        return view;
    }
    bytes = ToBytes(srcF);
    return vector<double>(srcF.begin(), srcF.end());
}

bool UpdateDataDesc(op::Data& data, const TensorDesc& desc)
{
    return data.update_input_desc_x(desc) == ge::GRAPH_SUCCESS && data.update_output_desc_y(desc) == ge::GRAPH_SUCCESS;
}

// LRNGrad golden: D_j = bias + alpha*sum_{k in W(j)} x_k^2;
// z_j = g_j*D_j^(-beta) - 2*alpha*beta*x_j*sum_{k in W(j)} y_k*g_k/D_k (NCHW)
vector<double> LRNGradGolden(const vector<double>& g, const vector<double>& x, const vector<double>& y, int64_t n,
                             int64_t c, int64_t hw, int64_t radius, double bias, double alpha, double beta)
{
    vector<double> d(static_cast<size_t>(n * c * hw), 0.0);
    for (int64_t i = 0; i < n * c * hw; i++) {
        const int64_t pos = i % hw;
        const int64_t ch = (i / hw) % c;
        double sumSq = 0.0;
        for (int64_t k = std::max<int64_t>(0, ch - radius); k <= std::min<int64_t>(c - 1, ch + radius); k++) {
            const double xv = x[static_cast<size_t>((i / (c * hw)) * c * hw + k * hw + pos)];
            sumSq += xv * xv;
        }
        d[i] = bias + alpha * sumSq;
    }
    vector<double> z(static_cast<size_t>(n * c * hw), 0.0);
    for (int64_t i = 0; i < n * c * hw; i++) {
        const int64_t pos = i % hw;
        const int64_t ch = (i / hw) % c;
        double cross = 0.0;
        for (int64_t k = std::max<int64_t>(0, ch - radius); k <= std::min<int64_t>(c - 1, ch + radius); k++) {
            const size_t idx = static_cast<size_t>((i / (c * hw)) * c * hw + k * hw + pos);
            cross += y[idx] * g[idx] / d[idx];
        }
        z[i] = g[i] * std::pow(d[i], -beta) - 2.0 * alpha * beta * x[i] * cross;
    }
    return z;
}

struct TestCase {
    string name;
    vector<int64_t> shape; // NCHW
    int64_t depthRadius;
    double bias;
    double alpha;
    double beta;
    DataType dtype;
    double relTol;
};
} // namespace

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;

    const TestCase cases[] = {
        {"tiny_single_task_fp32", {1, 7, 2, 4}, 2, 1.0, 0.1, 0.75, DT_FLOAT, 1e-4},
        {"tiny_fp16", {1, 7, 1, 5}, 2, 1.0, 0.1, 0.75, DT_FLOAT16, 1e-2},
        {"alexnet_norm2_fp32", {1, 256, 13, 13}, 2, 2.0, 1e-4, 0.75, DT_FLOAT, 1e-4},
        {"alexnet_norm2_fp16", {1, 256, 13, 13}, 2, 2.0, 1e-4, 0.75, DT_FLOAT16, 1e-2},
        {"googlenet_norm1_fp32", {1, 64, 56, 56}, 2, 1.0, 1e-4, 0.75, DT_FLOAT, 1e-4},
        {"tf_default_radius5_fp32", {2, 40, 5, 7}, 5, 1.0, 1.0, 0.5, DT_FLOAT, 1e-4},
        {"radius0_fp16", {1, 33, 2, 9}, 0, 1.0, 0.25, 0.75, DT_FLOAT16, 1e-2},
        {"channel_tail_fp32", {2, 37, 3, 21}, 2, 1.0, 0.25, 0.75, DT_FLOAT, 1e-4},
    };

    printf("[LRNGrad] start GE initialize\n");
    // Card 0 by convention of the GE graph examples in this repository; passed in both option sets
    std::map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    GeRuntimeGuard geRuntime(globalOptions);
    if (!geRuntime.Initialized()) {
        printf("[LRNGrad] ERROR - GEInitialize failed: %s\n", GetGeError().c_str());
        return FAILED;
    }
    printf("[LRNGrad] GEInitialize success\n");

    // Declared after the GE guard so the Session is destroyed before GEFinalize
    std::map<ge::AscendString, ge::AscendString> sessionOptions = {{"ge.exec.deviceId", "0"}};
    std::unique_ptr<ge::Session> session(new (std::nothrow) ge::Session(sessionOptions));
    if (session == nullptr) {
        printf("[LRNGrad] ERROR - create Session failed\n");
        return FAILED;
    }

    int passed = 0;
    int failed = 0;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const auto& tc = cases[ci];
        const int64_t n = tc.shape[0];
        const int64_t c = tc.shape[1];
        const int64_t hw = tc.shape[2] * tc.shape[3];
        const int64_t elemCount = n * c * hw;
        printf("\n=== Case %zu: %s | shape=(%ld,%ld,%ld,%ld) r=%ld dtype=%d ===\n", ci, tc.name.c_str(), n, c,
               tc.shape[2], tc.shape[3], tc.depthRadius, static_cast<int>(tc.dtype));

        // Inputs: random x, y = LRN(x), random grads (magnitudes typical of training)
        vector<double> xd(static_cast<size_t>(elemCount));
        vector<double> yd(static_cast<size_t>(elemCount));
        vector<double> gd(static_cast<size_t>(elemCount));
        srand(42);
        for (int64_t i = 0; i < elemCount; i++) {
            xd[i] = -2.0 + 4.0 * rand() / RAND_MAX;
            gd[i] = -0.5 + 1.0 * rand() / RAND_MAX;
        }
        for (int64_t i = 0; i < elemCount; i++) {
            const int64_t pos = i % hw;
            const int64_t ch = (i / hw) % c;
            double sumSq = 0.0;
            for (int64_t k = std::max<int64_t>(0, ch - tc.depthRadius);
                 k <= std::min<int64_t>(c - 1, ch + tc.depthRadius); k++) {
                const double xv = xd[static_cast<size_t>((i / (c * hw)) * c * hw + k * hw + pos)];
                sumSq += xv * xv;
            }
            const double d = tc.bias + tc.alpha * sumSq;
            yd[i] = xd[i] * std::pow(d, -tc.beta);
        }
        // The golden uses the same finalized data and float-precision attribute values as the kernel
        vector<uint8_t> gradsBuf;
        vector<uint8_t> xBuf;
        vector<uint8_t> yBuf;
        const vector<double> gradsIn = MakeInput(tc.dtype, gd, gradsBuf);
        const vector<double> xIn = MakeInput(tc.dtype, xd, xBuf);
        const vector<double> yIn = MakeInput(tc.dtype, yd, yBuf);
        const vector<double> golden = LRNGradGolden(
            gradsIn, xIn, yIn, n, c, hw, tc.depthRadius, static_cast<double>(static_cast<float>(tc.bias)),
            static_cast<double>(static_cast<float>(tc.alpha)), static_cast<double>(static_cast<float>(tc.beta)));

        Graph graph("lrn_grad_graph");
        TensorDesc inDesc(ge::Shape(tc.shape), FORMAT_NCHW, tc.dtype);
        inDesc.SetPlacement(ge::kPlacementHost);
        inDesc.SetFormat(FORMAT_NCHW);

        auto gradsData = op::Data("grads");
        gradsData.set_attr_index(0);
        auto xData = op::Data("x");
        xData.set_attr_index(1);
        auto yData = op::Data("y");
        yData.set_attr_index(2);
        if (!UpdateDataDesc(gradsData, inDesc) || !UpdateDataDesc(xData, inDesc) || !UpdateDataDesc(yData, inDesc)) {
            printf("  FAIL: update Data desc failed\n");
            failed++;
            continue;
        }

        TensorDesc outDesc(ge::Shape(tc.shape), FORMAT_NCHW, tc.dtype);
        outDesc.SetPlacement(ge::kPlacementHost);
        outDesc.SetFormat(FORMAT_NCHW);

        auto lrnGradOp = op::LRNGrad("lrn_grad");
        lrnGradOp.set_input_grads(gradsData);
        lrnGradOp.set_input_x(xData);
        lrnGradOp.set_input_y(yData);
        lrnGradOp.set_attr_depth_radius(tc.depthRadius);
        lrnGradOp.set_attr_bias(static_cast<float>(tc.bias));
        lrnGradOp.set_attr_alpha(static_cast<float>(tc.alpha));
        lrnGradOp.set_attr_beta(static_cast<float>(tc.beta));
        if (lrnGradOp.update_input_desc_grads(inDesc) != ge::GRAPH_SUCCESS ||
            lrnGradOp.update_input_desc_x(inDesc) != ge::GRAPH_SUCCESS ||
            lrnGradOp.update_input_desc_y(inDesc) != ge::GRAPH_SUCCESS ||
            lrnGradOp.update_output_desc_z(outDesc) != ge::GRAPH_SUCCESS) {
            printf("  FAIL: update LRNGrad desc failed\n");
            failed++;
            continue;
        }

        if (graph.AddOp(gradsData) != ge::GRAPH_SUCCESS || graph.AddOp(xData) != ge::GRAPH_SUCCESS ||
            graph.AddOp(yData) != ge::GRAPH_SUCCESS || graph.AddOp(lrnGradOp) != ge::GRAPH_SUCCESS) {
            printf("  FAIL: AddOp failed: %s\n", GetGeError().c_str());
            failed++;
            continue;
        }
        vector<Operator> graphInputs{gradsData, xData, yData};
        vector<Operator> graphOutputs{lrnGradOp};
        graph.SetInputs(graphInputs).SetOutputs(graphOutputs);

        // Built from the byte buffers, not gd/xd/yd: those hold the generated data as double, and feeding the bit
        // pattern of a double buffer into the graph would truncate and misalign
        const uint32_t elemSize = GetDataTypeSize(tc.dtype);
        const size_t dataLen = static_cast<size_t>(elemCount) * elemSize;
        Tensor gradsTensor(inDesc, gradsBuf.data(), dataLen);
        Tensor xTensor(inDesc, xBuf.data(), dataLen);
        Tensor yTensor(inDesc, yBuf.data(), dataLen);
        vector<Tensor> inputs{gradsTensor, xTensor, yTensor};

        const uint32_t graphId = static_cast<uint32_t>(ci);
        std::map<AscendString, AscendString> graphOptions = {};
        if (session->AddGraph(graphId, graph, graphOptions) != SUCCESS) {
            printf("  FAIL: AddGraph failed: %s\n", GetGeError().c_str());
            failed++;
            continue;
        }
        vector<Tensor> outputs;
        const Status runRet = session->RunGraph(graphId, inputs, outputs);
        if (runRet != SUCCESS || outputs.empty()) {
            printf("  FAIL: RunGraph failed (ret=%d): %s\n", runRet, GetGeError().c_str());
            failed++;
            continue;
        }

        {
            const TensorDesc& gotDesc = outputs[0].GetTensorDesc();
            if (gotDesc.GetDataType() != tc.dtype || gotDesc.GetShape().GetShapeSize() != elemCount) {
                printf("  FAIL: output desc mismatch (dtype=%d size=%ld want=%ld)\n",
                       static_cast<int>(gotDesc.GetDataType()), gotDesc.GetShape().GetShapeSize(), elemCount);
                failed++;
                continue;
            }
        }
        const uint8_t* rawData = outputs[0].GetData();
        if (rawData == nullptr) {
            printf("  FAIL: output data is null\n");
            failed++;
            continue;
        }
        vector<double> got(static_cast<size_t>(elemCount), 0.0);
        if (tc.dtype == DT_FLOAT16) {
            const uint16_t* fp16 = reinterpret_cast<const uint16_t*>(rawData);
            for (int64_t i = 0; i < elemCount; i++) {
                got[i] = static_cast<double>(Fp16ToFp32(fp16[i]));
            }
        } else {
            const float* fp32 = reinterpret_cast<const float*>(rawData);
            for (int64_t i = 0; i < elemCount; i++) {
                got[i] = static_cast<double>(fp32[i]);
            }
        }

        int mismatches = 0;
        double maxNormErr = 0.0;
        for (int64_t i = 0; i < elemCount; i++) {
            const double absErr = std::abs(got[i] - golden[i]);
            const double normErr = absErr / (ABS_TOL + tc.relTol * std::abs(golden[i]));
            if (normErr > maxNormErr) {
                maxNormErr = normErr;
            }
            if (normErr > 1.0) {
                if (mismatches < 3) {
                    printf("  mism[%ld]: exp=%.6e act=%.6e normErr=%.2e\n", i, golden[i], got[i], normErr);
                }
                mismatches++;
            }
        }

        if (mismatches == 0) {
            printf("  PASS (maxNormErr=%.2e)\n", maxNormErr);
            passed++;
        } else {
            printf("  FAIL: %d/%ld mismatches (maxNormErr=%.2e)\n", mismatches, elemCount, maxNormErr);
            failed++;
        }
    }

    printf("\n=== LRNGrad GEIR result: %d PASS, %d FAIL ===\n", passed, failed);
    return (failed == 0) ? SUCCESS : FAILED;
}
