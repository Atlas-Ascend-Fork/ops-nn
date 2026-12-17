/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_mat_mul_acc_fp32.cpp
 * \brief aclnn eager-mode test case for MatMulAccFp32.
 *
 *   acc[M, N] = a[M, K] @ b[K, N]        fp16 in, fp32 accumulator out
 *
 * The reference is a host golden evaluated on exactly the fp16 payload the device receives: the host
 * rounds a/b to fp16 first, the golden expands that same rounded value back to float, and the
 * products are accumulated in double so the host adds no rounding of its own. Comparing against the
 * pre-rounding decimal values would compare the kernel against a reference computed from different
 * inputs and hide real errors.
 *
 * Mismatch detection treats a non-finite device value (NaN or +-Inf) as a hard failure: a bare
 * `err > tolerance` test would silently accept NaN, because every comparison against NaN is false.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_mat_mul_acc_fp32.h"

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

// Mixed tolerance for a FLOAT32 output (ops precision standard: atol 2^-16, rtol 2^-10), plus the
// standard's matched-ratio rule. The operator accumulates fp16 products in fp32; the golden
// accumulates the same products in double, so the only difference is fp32 accumulation order.
// A handful of outputs that land close to zero can therefore exceed atol in absolute terms without
// the kernel being wrong, which is exactly what the 99% matched-ratio rule allows.
constexpr double kAtol = 1.5e-5;  // 2^-16
constexpr double kRtol = 9.77e-4; // 2^-10
constexpr double kRequiredMatchedRatio = 0.99;
constexpr double kMaxAbsErrLimit = 1e-2; // FLOAT32: max(1e-2, 32 * ULP)

// True when the device value `got` must be reported as a mismatch against `golden`.
//
// A non-finite `got` is always a failure: NaN would otherwise pass silently because every comparison
// with NaN is false. A non-finite `golden` is also a failure -- the reference producing NaN/Inf means
// the case itself is broken, and the `err` NaN that follows must not be allowed to mask that.
inline bool IsMismatch(double got, double golden)
{
    if (!std::isfinite(got) || !std::isfinite(golden)) {
        return true;
    }
    const double err = std::fabs(got - golden);
    return err > kAtol + kRtol * std::fabs(golden);
}

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

// fp16 inputs are carried as real half payloads (aclFloat16 == uint16_t), not as float buffers
// reinterpreted by size, so the device receives exactly the values the golden is built from.
int CreateAclTensorF16(const std::vector<uint16_t>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                       aclTensor** tensor)
{
    const auto size = GetShapeSize(shape) * static_cast<int64_t>(sizeof(uint16_t));
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_FLOAT16, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int CreateAclTensorF32(const std::vector<float>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                       aclTensor** tensor)
{
    const auto size = GetShapeSize(shape) * static_cast<int64_t>(sizeof(float));
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_FLOAT, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

// Host golden in double. `a`/`b` must already be the fp16 payload the device receives, expanded to
// float. The k-j-i order keeps the inner loop a contiguous axpy over one golden row so the host
// reference stays fast even for the larger cases.
std::vector<double> MatMulAccGolden(const std::vector<float>& a, const std::vector<float>& b, int64_t m, int64_t k,
                                    int64_t n)
{
    std::vector<double> golden(static_cast<size_t>(m * n), 0.0);
    for (int64_t i = 0; i < m; i++) {
        double* __restrict row = &golden[static_cast<size_t>(i * n)];
        for (int64_t p = 0; p < k; p++) {
            const double av = static_cast<double>(a[static_cast<size_t>(i * k + p)]);
            const float* __restrict bRow = &b[static_cast<size_t>(p * n)];
            for (int64_t j = 0; j < n; j++) {
                row[j] += av * static_cast<double>(bRow[j]);
            }
        }
    }
    return golden;
}

// Self-check for IsMismatch: a NaN / +Inf / -Inf device value must fail, a matching finite value must
// pass, and a non-finite reference must fail even when the device value is finite.
// Runs before any device work so a broken predicate fails the example by exit code alone.
int SelfCheckMismatch()
{
    struct Case {
        double got;
        double golden;
        bool expectMismatch;
        const char* what;
    };
    const Case cases[] = {
        {std::nan(""), 1.0, true, "got NaN vs finite golden"},
        {INFINITY, 1.0, true, "got +Inf vs finite golden"},
        {-INFINITY, 1.0, true, "got -Inf vs finite golden"},
        {1.0, std::nan(""), true, "finite got vs NaN golden"},
        {1.0, INFINITY, true, "finite got vs +Inf golden"},
        {1.0, -INFINITY, true, "finite got vs -Inf golden"},
        {0.5, 0.5, false, "exact match"},
        {0.5 + 1e-6, 0.5, false, "small error inside tolerance"},
        {0.5 + 1e-1, 0.5, true, "large error outside tolerance"},
        {0.0, 0.0, false, "both zero"},
    };
    int failures = 0;
    for (const auto& cs : cases) {
        const bool got = IsMismatch(cs.got, cs.golden);
        const bool ok = (got == cs.expectMismatch);
        if (!ok) {
            failures++;
        }
        // Print every case, not just failures: this is the evidence that NaN / +-Inf are actually
        // rejected rather than silently accepted, so it must be visible in a passing run too.
        LOG_PRINT("[self-check] %s: %s -> IsMismatch=%d (expected %d)\n", ok ? "ok  " : "FAIL", cs.what,
                  static_cast<int>(got), static_cast<int>(cs.expectMismatch));
    }
    LOG_PRINT("[self-check] IsMismatch predicate: %zu cases, %d failure(s) -> %s\n", sizeof(cases) / sizeof(cases[0]),
              failures, failures == 0 ? "pass" : "FAIL");
    return failures;
}

// Run one case: a[M,K] x b[K,N] -> acc[M,N].
int RunOneCase(aclrtStream stream, int64_t M, int64_t K, int64_t N)
{
    LOG_PRINT("=== case M=%ld K=%ld N=%ld ===\n", M, K, N);
    std::vector<int64_t> aShape = {M, K};
    std::vector<int64_t> bShape = {K, N};
    std::vector<int64_t> accShape = {M, N};

    // Values with non-terminating fp16 expansions (0.04 / 0.05 steps) so the fp16 rounding the host
    // performs is actually observable in the golden: 81% of these entries change when rounded to fp16,
    // which makes an accidental "golden from the pre-rounding floats" bug show up immediately.
    std::vector<float> aHostF32(GetShapeSize(aShape), 0.0f);
    for (size_t i = 0; i < aHostF32.size(); i++) {
        aHostF32[i] = static_cast<float>(static_cast<int64_t>(i % 37) - 18) * 0.04f;
    }
    std::vector<float> bHostF32(GetShapeSize(bShape), 0.0f);
    for (size_t i = 0; i < bHostF32.size(); i++) {
        bHostF32[i] = static_cast<float>(static_cast<int64_t>(i % 53) - 26) * 0.05f;
    }

    // Real fp16 payloads on the device: round explicitly, element by element.
    std::vector<uint16_t> aHostHalf(aHostF32.size());
    for (size_t i = 0; i < aHostF32.size(); i++) {
        aHostHalf[i] = aclFloatToFloat16(aHostF32[i]);
    }
    std::vector<uint16_t> bHostHalf(bHostF32.size());
    for (size_t i = 0; i < bHostF32.size(); i++) {
        bHostHalf[i] = aclFloatToFloat16(bHostF32[i]);
    }

    // The reference must be built from the same fp16 payload the device gets, i.e. expand aHostHalf
    // back to float.
    std::vector<float> aForGolden(aHostHalf.size());
    for (size_t i = 0; i < aHostHalf.size(); i++) {
        aForGolden[i] = aclFloat16ToFloat(aHostHalf[i]);
    }
    std::vector<float> bForGolden(bHostHalf.size());
    for (size_t i = 0; i < bHostHalf.size(); i++) {
        bForGolden[i] = aclFloat16ToFloat(bHostHalf[i]);
    }

    std::vector<float> accHostData(GetShapeSize(accShape), 0.0f);

    void* aDeviceAddr = nullptr;
    void* bDeviceAddr = nullptr;
    void* accDeviceAddr = nullptr;
    aclTensor* a = nullptr;
    aclTensor* b = nullptr;
    aclTensor* acc = nullptr;

    auto ret = CreateAclTensorF16(aHostHalf, aShape, &aDeviceAddr, &a);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensorF16(bHostHalf, bShape, &bDeviceAddr, &b);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensorF32(accHostData, accShape, &accDeviceAddr, &acc);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnMatMulAccFp32GetWorkspaceSize(a, b, acc, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMatMulAccFp32GetWorkspaceSize failed. ERROR: %d.\n[ERROR msg]%s", ret,
                                            aclGetRecentErrMsg());
              return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d.\n", ret); return ret);
    }

    ret = aclnnMatMulAccFp32(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnMatMulAccFp32 failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg());
              return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d.\n", ret); return ret);

    // Copy the fp32 accumulator back.
    const int64_t total = GetShapeSize(accShape);
    std::vector<float> resultData(static_cast<size_t>(total), 0.0f);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(float), accDeviceAddr,
                      static_cast<size_t>(total) * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);

    const std::vector<double> golden = MatMulAccGolden(aForGolden, bForGolden, M, K, N);
    int64_t mismatch = 0;
    int64_t nonFinite = 0;
    int64_t reported = 0;
    double maxAbsErr = 0.0;
    for (int64_t i = 0; i < total; i++) {
        const double got = static_cast<double>(resultData[static_cast<size_t>(i)]);
        const double gld = golden[static_cast<size_t>(i)];
        const double err = std::fabs(got - gld);
        // A non-finite value on either side is an unconditional failure, counted separately from the
        // tolerance-based mismatch count: on a large tensor a single NaN would otherwise be hidden by
        // the 99% matched-ratio rule (0.9997 matched still "passes"). A non-finite golden also means
        // the case itself is broken.
        if (!std::isfinite(got) || !std::isfinite(gld)) {
            nonFinite++;
            if (reported < 5) {
                reported++;
                LOG_PRINT("  non-finite idx=%ld got=%.9g golden=%.9g\n", (long)i, got, gld);
            }
            continue;
        }
        if (IsMismatch(got, gld)) {
            mismatch++;
            if (reported < 5) {
                reported++;
                LOG_PRINT("  mismatch idx=%ld got=%.9g golden=%.9g err=%.9g\n", (long)i, got, gld, err);
            }
        }
        if (std::isfinite(err)) {
            maxAbsErr = std::max(maxAbsErr, err);
        }
    }
    const double matchedRatio = total > 0 ?
                                    static_cast<double>(total - nonFinite - mismatch) / static_cast<double>(total) :
                                    1.0;
    const bool pass = (nonFinite == 0) && (matchedRatio >= kRequiredMatchedRatio) && (maxAbsErr <= kMaxAbsErrLimit);
    LOG_PRINT("[M=%ld K=%ld N=%ld] total %ld, mismatch %ld, non-finite %ld (matched_ratio %.6f), "
              "maxAbsErr %.3e -> %s\n",
              M, K, N, (long)total, (long)mismatch, (long)nonFinite, matchedRatio, maxAbsErr, pass ? "pass" : "FAIL");

    aclDestroyTensor(a);
    aclDestroyTensor(b);
    aclDestroyTensor(acc);
    aclrtFree(aDeviceAddr);
    aclrtFree(bDeviceAddr);
    aclrtFree(accDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    return pass ? 0 : 1;
}

int main(int argc, char** argv)
{
    // `--self-check` runs only the mismatch-predicate unit checks (no device needed) and exits with
    // their failure count; the default run does the self-check first and then the device cases.
    const bool selfCheckOnly = (argc > 1 && std::string(argv[1]) == "--self-check");
    const int selfCheckFailures = SelfCheckMismatch();
    if (selfCheckOnly) {
        return selfCheckFailures == 0 ? 0 : 1;
    }

    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    int failures = selfCheckFailures;
    // Small N (kept whole by the tiling), square, N above the keep-whole threshold (library splitter),
    // and the degenerate 1x1.
    failures += RunOneCase(stream, 256, 512, 128);
    failures += RunOneCase(stream, 512, 512, 512);
    failures += RunOneCase(stream, 128, 1024, 2048);
    failures += RunOneCase(stream, 1, 16, 1);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    LOG_PRINT("MatMulAccFp32 example %s\n", failures == 0 ? "PASSED" : "FAILED");
    return failures == 0 ? 0 : 1;
}
