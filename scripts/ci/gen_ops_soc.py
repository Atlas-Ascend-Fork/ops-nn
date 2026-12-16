#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import os
import re


def should_skip_directory(dir_name):
    """
    判断该目录是否应该跳过
    """
    skip_dirs = {
        "build",
        "cmake",
        "common",
        "docs",
        "examples",
        "experimental",
        "scripts",
        "tests",
        "third_party",
    }
    return dir_name in skip_dirs


def parse_foreach_config(config_str):
    """
    解析 FOREACH_OPDEF 中的配置字符串
    """

    found_configs = []
    config_str_upper = config_str.upper()

    priority_checks = [
        ("A2", "ascend910b"),
        ("910_93", "ascend910_93"),
        ("A5", "ascend950"),
        ("910_55", "ascend910_55"),
        ("910B", "ascend910b"),
        ("910B_93", "ascend910_93"),
        ("910B_95", "ascend950"),
        ("950", "ascend950"),
        ("350", "ascend350"),
        ("910", "ascend910"),
    ]

    for key, value in priority_checks:
        if key in config_str_upper and value not in found_configs:
            found_configs.append(value)

    return found_configs


def extract_static_map_configs(content):
    """
    从静态map中提取配置名称
    """
    configs = []

    map_patterns = [
        r"static\s+const\s+std::map<std::string[^>]*>\s+\w+\s*=\s*\{([^}]+)\}",
        r'\{"([a-zA-Z0-9_]+)"[^}]*\}',
    ]

    for pattern in map_patterns:
        matches = re.findall(pattern, content, re.DOTALL)
        for match in matches:
            config_matches = re.findall(r'"([a-zA-Z0-9_]+)"', match)
            for config in config_matches:
                if config not in configs:
                    configs.append(config)

    return list(set(configs))


def extract_set_ascend_config_calls(content):
    """
    提取 SetAscendConfig 调用中的配置名称
    """
    configs = []

    pattern1 = r'SetAscendConfig\([^,]+,\s*"([^"]+)"\)'
    pattern2 = r'SetAscendConfig\([^,]+,\s*"([^"]+)",\s*"([^"]+)"\)'

    matches1 = re.findall(pattern1, content)
    for match in matches1:
        if match not in configs:
            configs.append(match)

    matches2 = re.findall(pattern2, content)
    for match in matches2:
        version, dst_version = match
        if version not in configs:
            configs.append(version)
        if dst_version not in configs:
            configs.append(dst_version)

    return list(set(configs))


def extract_foreach_opdef_configs(content):
    """
    提取 FOREACH_OPDEF 相关格式的配置
    """
    configs = []

    pattern1 = r"FOREACH_OPDEF\(([^,]+),"
    matches1 = re.findall(pattern1, content)
    for match in matches1:
        config_str = match.strip()
        configs.extend(parse_foreach_config(config_str))

    pattern2 = r"FOREACH_OPDEF_END_([^(]+)\("
    matches2 = re.findall(pattern2, content)
    for match in matches2:
        config_str = match.strip()
        configs.extend(parse_foreach_config(config_str))

    return list(set(configs))


ARCH_TO_SOC = {
    "DAV_1001": ["ascend910"],
    "DAV_2002": ["ascend310p"],
    "DAV_2201": ["ascend910b", "ascend910_93"],
    "DAV_3002": ["ascend310b"],
    "DAV_3003": ["kirinx90"],
    "DAV_3004": ["ascend031"],
    "DAV_3102": ["ascend610lite"],
    "DAV_3113": ["kirin9030"],
    "DAV_3505": ["ascend035"],
    "DAV_3510": ["ascend950", "ascend350"],
    "DAV_5102": ["mc62", "ascend630"],
    "DAV_5162": ["ascend5162"],
    "DAV_9201": ["ascend960dt"],
    "DAV_9202": ["ascend960pr"],
}


def extract_traditional_aicore_configs(content):
    """
    提取传统的 AICore 配置名称
    """
    configs = []

    traditional_patterns = [
        r'this->AICore\(\)\.AddConfig\("([a-zA-Z0-9_]+)"',
        r'\.AddConfig\("([a-zA-Z0-9_]+)"',
        r'AddConfig\("([a-zA-Z0-9_]+)"',
    ]

    for pattern in traditional_patterns:
        matches = re.findall(pattern, content)
        for match in matches:
            if match not in configs:
                configs.append(match)

    arch_matches = re.findall(r"AddConfigByArch.*?(DAV_[0-9]+)", content)
    for arch in arch_matches:
        for soc in ARCH_TO_SOC.get(arch, []):
            if soc not in configs:
                configs.append(soc)

    return configs


def extract_ai_core_configs(file_path):
    """
    从 _def.cpp 文件中提取 AICore 配置名称
    """
    configs = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # 方法1：匹配传统的 AICore 配置
        traditional_configs = extract_traditional_aicore_configs(content)
        if traditional_configs:
            configs.extend(traditional_configs)

        # 方法2：匹配 FOREACH_OPDEF 相关格式
        foreach_configs = extract_foreach_opdef_configs(content)
        if foreach_configs:
            configs.extend(foreach_configs)

        # 方法3：匹配静态map + SetAscendConfig 格式
        static_map_configs = extract_static_map_configs(content)
        set_ascend_configs = extract_set_ascend_config_calls(content)

        all_other_configs = list(set(static_map_configs + set_ascend_configs))
        if all_other_configs:
            configs.extend(all_other_configs)

        # 去重并返回
        return list(set(configs))

    except Exception as e:
        print(f"读取文件 {file_path} 时出错: {e}")
        return []


# 拆模板分组字典：需要按 kernel 拆分到多台机器编译的大算子，对应 soc 下该算子的拆分组数。
# 分组数为初始经验值，需按实测编译耗时校准（与 ops-transformer 的 group_op_dict 同机制）。
group_op_dict = {
    "ascend350": {
        "lp_norm_v2": 5,
        "quant_batch_matmul_v3": 8,
    },
    "ascend950": {
        "lp_norm_v2": 5,
        "quant_batch_matmul_v3": 8,
    },
    "ascend960dt": {
        "lp_norm_v2": 5,
        "quant_batch_matmul_v3": 8,
        "extend_conv2d": 9,
    },
    "ascend960pr": {
        "lp_norm_v2": 5,
        "quant_batch_matmul_v3": 8,
        "extend_conv2d": 9,
    },
}


def collect_ops_by_soc(repository_path, soc):
    """
    遍历仓内 *_def.cpp，返回在该 soc 上有 AICore 配置的算子名列表（排序去重）
    """
    init_oplist = []
    for root, dirs, files in os.walk(repository_path):
        # 过滤掉不需要的目录
        dirs[:] = [d for d in dirs if not should_skip_directory(d)]

        for file in files:
            if file.endswith("_def.cpp"):
                full_path = os.path.join(root, file)
                op_name = file.replace("_def.cpp", "")

                # 提取 AICore 配置
                ai_core_configs = extract_ai_core_configs(full_path)
                if soc in ai_core_configs:
                    init_oplist.append(op_name)

    return sorted(set(init_oplist))


def grouped(repository_path, soc, group_size):
    """
    生成拆模板编译任务行，行为风格与 ops-transformer 的 gen_ops_soc.py 对齐：
      - group_op_dict 中的大算子：拆为 op,N-i 形式的行（N=组数, i=组号, 取值 [0,N)），
        kernel 侧按 (kernel序号 - i) % N == 0 选取，多机行集合互斥且并集为全集
      - 其余算子：整算子一行
    行按 round-robin 分配到 group_size 个机器组
    """
    op_rows = []
    for op_name in collect_ops_by_soc(repository_path, soc):
        op_group_size = group_op_dict.get(soc, {}).get(op_name, 0)
        if op_group_size > 0:
            # 不按机器数截断：同算子多行落同一台机器时，由 kernel 生成侧
            # (build_binary_opc_gen_task.sh) 的多规格并集逻辑保证正确合并
            for i in range(op_group_size):
                op_rows.append(f"{op_name},{op_group_size}-{i}")
        else:
            op_rows.append(op_name)

    result = [[] for _ in range(group_size)]
    for idx, row in enumerate(op_rows):
        result[idx % group_size].append(row)

    return result


def main(repository_path, soc, group_size):
    return grouped(repository_path, soc, group_size)
