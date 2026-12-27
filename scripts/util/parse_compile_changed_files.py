#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import os
import sys
import logging
from dependency_parser import OpDependenciesParser
from changed_ops import resolve_changed_op
from parse_changed_files import file_filter, require_env_path


logger = logging.getLogger()
logging.basicConfig(level=logging.INFO, stream=sys.stdout)
OP_CATEGORY_LIST = []


if __name__ == "__main__":
    base_path = require_env_path("BASE_PATH")
    build_path = require_env_path("BUILD_PATH")
    changed_files_info_file = sys.argv[1]
    is_experimental = sys.argv[2] == "TRUE"
    changed_files = []
    if not os.path.exists(changed_files_info_file):
        logging.error(
            "[ERROR] change file is not exist, can not get file change info in this pull request."
        )
        exit(1)
    with open(changed_files_info_file) as or_f:
        changed_files = or_f.readlines()
    parser = OpDependenciesParser(build_path)
    OP_CATEGORY_LIST.extend(parser.get_category_list())
    ops = set()
    for changed_file in changed_files:
        file_exists = os.path.exists(changed_file.strip())
        changed_file = str(os.path.relpath(changed_file, base_path)).strip()
        changed_file = changed_file.replace(os.sep, "/")
        if file_filter(changed_file) is False:
            continue
        resolved = resolve_changed_op(changed_file.split("/"), set(OP_CATEGORY_LIST))
        if resolved is None:
            continue
        prefix, second, is_common = resolved
        if not os.path.isdir(os.path.join(base_path, prefix, second)):
            continue
        # 本构建模式(is_experimental)只取对应命名空间：experimental编译不收主类目路径
        if prefix.startswith("experimental/") != is_experimental:
            continue
        op_name = f"{prefix.split('/')[-1]}.common" if is_common else second
        if not file_exists and op_name not in parser.all_category_ops.get(
            prefix.split("/")[-1], []
        ):
            continue
        ops.add(op_name)

    (_, reverse_op_dependencies) = parser.get_dependencies_by_ops(
        sorted(ops)
    )  # 获取反向依赖
    (op_dependencies, _) = parser.get_dependencies_by_ops(
        reverse_op_dependencies
    )  # 根据反向依赖，获取编译依赖
    compile_ops = ";".join(sorted(set(op_dependencies)))
    print("%s:%s" % (";".join(sorted(set(reverse_op_dependencies))), compile_ops))
