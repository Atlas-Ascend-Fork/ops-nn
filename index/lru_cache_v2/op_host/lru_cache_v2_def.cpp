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
 * \file lru_cache_v2_def.cpp
 * \brief
 */

#include <vector>

#include "register/op_def_registry.h"
#include "op_common/op_host/util/op_arch_helper.h"

namespace ops {
class LRUCacheV2 : public OpDef {
public:
    explicit LRUCacheV2(const char* name) : OpDef(name)
    {
        std::vector<ge::DataType> index_dtype_list = {ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64};
        std::vector<ge::DataType> data_dtype_list = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT};
        std::vector<ge::Format> format_list(index_dtype_list.size(), ge::FORMAT_ND);

        this->Input("index_list")
            .ParamType(REQUIRED)
            .DataType(index_dtype_list)
            .Format(format_list)
            .UnknownShapeFormat(format_list);
        this->Input("data")
            .ParamType(REQUIRED)
            .DataType(data_dtype_list)
            .Format(format_list)
            .UnknownShapeFormat(format_list);
        this->Input("cache")
            .ParamType(REQUIRED)
            .DataType(data_dtype_list)
            .Format(format_list)
            .UnknownShapeFormat(format_list);
        this->Input("tag")
            .ParamType(REQUIRED)
            .DataType(index_dtype_list)
            .Format(format_list)
            .UnknownShapeFormat(format_list);
        this->Input("is_last_call")
            .ParamType(REQUIRED)
            .DataType(index_dtype_list)
            .Format(format_list)
            .UnknownShapeFormat(format_list);

        this->Output("data")
            .ParamType(REQUIRED)
            .DataType(data_dtype_list)
            .Format(format_list)
            .UnknownShapeFormat(format_list);
        this->Output("cache")
            .ParamType(REQUIRED)
            .DataType(data_dtype_list)
            .Format(format_list)
            .UnknownShapeFormat(format_list);
        this->Output("tag")
            .ParamType(REQUIRED)
            .DataType(index_dtype_list)
            .Format(format_list)
            .UnknownShapeFormat(format_list);
        this->Output("index_offset_list")
            .ParamType(REQUIRED)
            .DataType(index_dtype_list)
            .Format(format_list)
            .UnknownShapeFormat(format_list);
        this->Output("not_in_cache_index_list")
            .ParamType(REQUIRED)
            .DataType(index_dtype_list)
            .Format(format_list)
            .UnknownShapeFormat(format_list);
        this->Output("not_in_cache_number")
            .ParamType(REQUIRED)
            .DataType(index_dtype_list)
            .Format(format_list)
            .UnknownShapeFormat(format_list);

        this->Attr("pre_route_count").AttrType(REQUIRED).Int();

        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_3510, aicore_config);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9201, aicore_config);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9202, aicore_config);
    }
};

OP_ADD(LRUCacheV2);
} // namespace ops
