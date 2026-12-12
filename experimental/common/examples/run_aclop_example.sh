#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# Copyright (c) 2026 dhltat.

set -euo pipefail

example_dir=$1
target=$2
shift 2
if [[ ${1:-} == --help ]]; then
    printf 'Usage: bash examples/run.sh [--build-only] [device_id]\nSource the CANN environment and install/source this operator OPP package first.\n'
    exit 0
fi
build_only=false
if [[ ${1:-} == --build-only ]]; then
    build_only=true
    shift
fi
if [[ -z ${ASCEND_HOME_PATH:-} ]]; then
    printf 'Source the CANN toolkit set_env.sh before running this example.\n' >&2
    exit 1
fi
build_dir=${CANN_EXAMPLE_BUILD_DIR:-"$example_dir/build"}
cmake -S "$example_dir" -B "$build_dir"
cmake --build "$build_dir" --parallel "${JOBS:-4}" --target "$target"
if [[ $build_only == true ]]; then
    exit 0
fi
exec "$build_dir/$target" "$@"
