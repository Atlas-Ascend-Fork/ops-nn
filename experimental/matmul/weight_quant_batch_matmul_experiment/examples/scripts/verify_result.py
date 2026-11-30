#!/usr/bin/python3
# coding=utf-8
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import sys
import numpy as np

relative_tol = 1e-6
absolute_tol = 1e-9
error_tol = 1e-3


def verify_result(output, golden):
    output = np.fromfile(output, dtype=np.float16).astype(np.float32).reshape(-1)
    golden = np.fromfile(golden, dtype=np.float16).astype(np.float32).reshape(-1)
    different_element_results = np.isclose(
        output, golden, rtol=relative_tol, atol=absolute_tol, equal_nan=True
    )
    different_element_indexes = np.flatnonzero(~different_element_results)
    different_output = output[different_element_indexes]
    different_golden = golden[different_element_indexes]
    with np.errstate(divide="ignore", invalid="ignore"):
        relative_errors = np.abs(different_output - different_golden) / np.abs(
            different_golden
        )

    out_of_tolerance = ~np.isfinite(relative_errors) | (relative_errors > error_tol)
    for index, relative_error in zip(
        different_element_indexes[:101], relative_errors[:101]
    ):
        print(
            "data index: %06d, expected: %-.9f, actual: %-.9f, rdiff: %-.6f"
            % (index, golden[index], output[index], relative_error)
        )
    error_ratio = np.count_nonzero(out_of_tolerance) / golden.size
    print("error ratio: %.4f, tolerance: %.4f" % (error_ratio, error_tol))
    return error_ratio <= error_tol


if __name__ == "__main__":
    try:
        res = verify_result(sys.argv[1], sys.argv[2])
        if not res:
            raise ValueError("[ERROR] result error")
        else:
            print("test pass")
    except Exception as e:
        print(e)
        sys.exit(1)
