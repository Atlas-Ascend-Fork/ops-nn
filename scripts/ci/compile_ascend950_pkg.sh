#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

declare -a ALL_INCLUDE_FILES=()
declare -a TODO_QUEUE=()
INCLUDE_TYPES=("--include=*.c" "--include=*.h" "--include=*.cpp" "--include=*.CPP" "--include=*.C" "--include=*.H")
CLASSIFY_SCOPE=""
CLASSIFY_TARGET=""
CLASSIFY_IS_EXP=0

run_build_command() {
    printf '%q ' "$@"
    echo
    if ! "$@"; then
        echo "build pkg error"
        exit 1
    fi
}

execute_run_file() {
    local pkg_type=$1
    local install_path=${2:-/tmp}
    local run_files=(./build_out/*.run)
    if [ ! -f "${run_files[0]}" ];then
        echo "no run pkg found"
        return 1
    fi
    chmod +x "${run_files[0]}"
    cmd=""${run_files[0]}" --install-path="$install_path""
    if [ $pkg_type == "builtin" ];then
        cmd+=" --full"
    else
        cmd+=" --force"
    fi
    echo $cmd
    if ! eval "$cmd"; then
        echo "execute pkg error"
        exit 1
    fi
}

is_in_array() {
    local elem="$1"
    local arr_name="$2"
    local -n arr="$arr_name"
    for item in "${arr[@]}"; do
        if [[ "$item" == "$elem" ]]; then
            return 0
        fi
    done
    return 1
}

# 判断算子目录是否具备公开OpType声明或op_api实现，与cmake/private_dependencies.cmake校验保持一致
has_public_op_definition() {
    local dir="${1%/}"
    compgen -G "${dir}/op_graph/*_proto*.h" >/dev/null && return 0
    compgen -G "${dir}/op_host/*_def*.cpp" >/dev/null && return 0
    compgen -G "${dir}/op_api/*.cpp" >/dev/null && return 0
    compgen -G "${dir}/op_host/op_api/*.cpp" >/dev/null && return 0
    return 1
}

# 判断文件修改是否不涉及950编译。
# 返回0：不涉及（跳过）；返回1：涉及，并输出动作：
#   CLASSIFY_SCOPE  = operator
#   CLASSIFY_TARGET = 算子名
#   CLASSIFY_IS_EXP = 1/0
is_950_compile_irrelevant() {
    local path="$1"
    local cat="" inner="" op="" op_root=""

    CLASSIFY_SCOPE="skip"
    CLASSIFY_TARGET=""
    CLASSIFY_IS_EXP=0

    # 1. 全局排除：文档、缓存、根级非构建文件、CI/三方产物、非A5架构
    case "$path" in
        *.md|*.pyc|build.sh|version.cmake|install_deps.sh|LICENSE*|NOTICE*|OAT.xml|classify_rule.yaml) return 0 ;;
        scripts/*|.gitcode/*|third_party/*|build_out/*) return 0 ;;
    esac
    [[ "$path" == *"/__pycache__/"* ]] && return 0
    [[ "$path" =~ (^|/)(arch20|arch22|arch31|arch51|arch92|docs?|examples?)/ ]] && return 0

    # 2. 归属：<cat>/<inner> 或 experimental/<cat>/<inner>
    if [[ "$path" =~ ^experimental/([^/]+)/(.+)$ ]]; then
        CLASSIFY_IS_EXP=1; cat="${BASH_REMATCH[1]}"; inner="${BASH_REMATCH[2]}"
    elif [[ "$path" =~ ^([^/]+)/(.+)$ ]]; then
        cat="${BASH_REMATCH[1]}"; inner="${BASH_REMATCH[2]}"
    fi
    if ! is_in_array "$cat" op_categories; then
        cat=""
        CLASSIFY_IS_EXP=0
    fi

    # 3. 算子目录
    if [[ -n "$cat" && "$inner" == */* ]]; then
        op="${inner%%/*}"
        if [[ "$CLASSIFY_IS_EXP" == "1" ]] && is_in_array "$op" experimental_dirs; then
            op_root="$current_dir/experimental/$cat/$op"
        elif [[ "$CLASSIFY_IS_EXP" == "0" ]] && is_in_array "$op" builtin_dirs; then
            op_root="$current_dir/$cat/$op"
        fi
    fi

    # 4. tests：仅算子目录内 st/**/arch35、assets 例外
    if [[ "$path" =~ (^|/)tests?/ ]]; then
        [[ -n "$op_root" ]] || return 0
        [[ "$path" =~ (^|/)tests?/st/(.*/)?arch35/ || "$path" =~ (^|/)tests?/assets/ ]] || return 0
    fi

    # 5. 算子目录：非950配置、无CANN实现不涉及
    if [[ -n "$op_root" ]]; then
        [[ "$path" =~ /op_host/config/ && ! "$path" =~ /op_host/config/ascend950/ ]] && return 0
        [[ -d "$op_root/op_kernel" || -d "$op_root/op_host" || -d "$op_root/op_api" || -d "$op_root/op_graph" ]] || return 0
        CLASSIFY_SCOPE="operator"
        CLASSIFY_TARGET="$op"
        return 1
    fi

    # 6. 其余（公共库、私有算子目录、类目/根级CMake等）不触发950编译
    return 0
}

recursive_find_includes() {
    local match_filename=$1
    local category_path=$2
    # 递归查找当前文件的所有包含文件
    local new_files=($(grep -rl "${INCLUDE_TYPES[@]}" "#include.*"$match_filename"" $category_path | sort -u))
    for file in "${new_files[@]}"; do
        local abs_file=$(realpath --relative-to=$(pwd) "$file")
        if ! is_in_array "$abs_file" "ALL_INCLUDE_FILES"; then
            ALL_INCLUDE_FILES+=("$abs_file")
            TODO_QUEUE+=("$abs_file")
        fi
    done

    if [[ ${#new_files[@]} -eq 0 ]]; then
        return
    fi

    local current_file
    while [[ ${#TODO_QUEUE[@]} -gt 0 ]]; do
        current_file="${TODO_QUEUE[0]}"
        TODO_QUEUE=("${TODO_QUEUE[@]:1}")
        local curr_filename=$(basename "$current_file")
        recursive_find_includes "$curr_filename" "$category_path"
    done
}

set -euo pipefail
# 获取算子类别列表
current_dir=$(pwd)
variables_cmake="cmake/variables.cmake"
op_category_list=$(
    perl -0777 -ne '
        if (/set\(OP_CATEGORY_LIST\s*(.*?)\)/s) {
            print $1
        }' \
        "$current_dir/$variables_cmake" \
    | grep -oP '"[^"]+"' \
    | sed 's/"//g' \
    | xargs
)
IFS=' ' read -r -a op_categories <<< "$op_category_list"
builtin_dirs=()
experimental_dirs=()
force_jit="false"
ops_only=""
pr_file="pr_filelist.txt"
THREAD_NUM="-j16"
while [[ $# -gt 0 ]]; do
    case "$1" in
        -force_jit)
            force_jit="true"
            if [[ ${2+x} && -n "$2" && "$2" != --* ]]; then
                shift
            fi
            shift
            ;;
        -pr_file)
            if [[ ${2+x} && -n "$2" && "$2" != --* ]]; then
                pr_file="$2"
                shift
            else
                echo "-pr_file use default value: $pr_file"
            fi
            shift
            ;;
        --ops_only)
            ops_only="--ops_only"
            shift
            ;;
        -j)
            if [[ ${2+x} && -n "$2" && "$2" != --* ]]; then
                THREAD_NUM="-j$2"
                shift
            else
                echo "-j use default value: 16"
            fi
            shift
            ;;
        -j*)
            THREAD_NUM="$1"
            shift
            ;;
        *)
            shift
            ;;
    esac
done


# 遍历每个分类 统计builtin_dirs和experimental_dirs算子目录列表
for category in "${op_categories[@]}"
do
    builtin_category_path="$current_dir/$category"
    if [ -d "$builtin_category_path" ]; then
        for dir in "$builtin_category_path"/*/
        do
            dir_name=$(basename "$dir")
            # 如果子目录名中有common或utils这类pattern，或目录无公开算子定义，则跳过
            if [[ "$dir_name" != *"common"* && "$dir_name" != *"utils"* ]] && has_public_op_definition "$dir"; then
                builtin_dirs+=("$dir_name")
            fi
        done
    fi
    exper_category_path="$current_dir/experimental/$category"
    if [ -d "$exper_category_path" ]; then
        for dir in "$exper_category_path"/*/
        do
            dir_name=$(basename "$dir")
            if [[ "$dir_name" != *"common"* && "$dir_name" != *"utils"* ]] && has_public_op_definition "$dir"; then
                experimental_dirs+=("$dir_name")
            fi
        done
    fi
done

builtin_ops_name=()
experimental_ops_name=()
build_all=${build_all:-"false"}

mapfile -t lines < ${pr_file}

for file_path in "${lines[@]}"
do
    file_path=$(echo "$file_path" | xargs)
    if [ -z "$file_path" ]; then
        continue
    fi
    if [[ "$file_path" == *.md ]]; then
        continue
    fi
    for category in "${op_categories[@]}"
    do
        REGEX_COMMON="^$category/(.*/)?[^/]*common[^/]*/.*\.[hH]$"
        REGEX_UTIL="^$category/(.*/)?[^/]*utils[^/]*/.*\.[hH]$"
        if [[ "$file_path" =~ $REGEX_COMMON || "$file_path" =~ $REGEX_UTIL ]]; then
            file_name=$(basename "$file_path")
            recursive_find_includes "$file_name" "$current_dir/$category"
            break
        fi
    done
done

for file_path in "${ALL_INCLUDE_FILES[@]}"; do
    if ! is_in_array "$file_path" "lines"; then
        lines+=("$file_path")
    fi
done

for file_path in "${lines[@]}"
do
    file_path=$(echo "$file_path" | xargs)
    if [ -z "$file_path" ]; then
        continue
    fi
    if [[ "$file_path" != *.md && ( "$file_path" == "common/"* || "$file_path" == "cmake/"* ) ]]; then
        build_all="true"
    fi
    if is_950_compile_irrelevant "$file_path"; then
        continue
    fi
    if [[ "$CLASSIFY_IS_EXP" == "1" ]]; then
        if ! is_in_array "$CLASSIFY_TARGET" experimental_ops_name; then
            experimental_ops_name+=("$CLASSIFY_TARGET")
        fi
    else
        if ! is_in_array "$CLASSIFY_TARGET" builtin_ops_name; then
            builtin_ops_name+=("$CLASSIFY_TARGET")
        fi
    fi
done

echo "related op: ${builtin_ops_name[*]}"
echo "related experimental op: ${experimental_ops_name[*]}"
echo "need build all: ${build_all}"
echo "force_jit: ${force_jit}"
a5_soc="ascend950"

if [[ ${#experimental_ops_name[@]} -gt 0 && "$force_jit" = "false" ]]; then
    experimental_ops_str=$(IFS=,; echo "${experimental_ops_name[*]}")
    build_args=(bash build.sh --pkg --experimental --ops="$experimental_ops_str" --soc="$a5_soc" "$THREAD_NUM" --cann_3rd_lib_path="${ASCEND_3RD_LIB_PATH}" --no_force)
    run_build_command "${build_args[@]}"
    execute_run_file "custom"
fi

if [ "${build_all}" == "true" ]; then
    build_args=(bash build.sh --pkg --jit --soc="$a5_soc" "$THREAD_NUM" --cann_3rd_lib_path="${ASCEND_3RD_LIB_PATH}")
    run_build_command "${build_args[@]}"
    execute_run_file "builtin"
fi

if [[ ${#builtin_ops_name[@]} -gt 0 ]]; then
    builtin_ops_str=$(IFS=,; echo "${builtin_ops_name[*]}")
    build_args=(bash build.sh --pkg)
    [[ "$force_jit" == "true" ]] && build_args+=(--jit)
    build_args+=(--ops="$builtin_ops_str" --soc="$a5_soc" "$THREAD_NUM" --cann_3rd_lib_path="${ASCEND_3RD_LIB_PATH}")
    [ -n "$ops_only" ] && build_args+=("$ops_only")
    run_build_command "${build_args[@]}"
    execute_run_file "custom"
fi
exit 0
