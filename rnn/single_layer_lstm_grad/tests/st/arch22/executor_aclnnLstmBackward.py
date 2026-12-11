#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import torch
import numpy as np
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat


def golden_lstm_backward_bidirectional(
    x,
    w,
    init_h,
    init_c,
    h,
    c,
    dy,
    dh_next,
    dc_next,
    i,
    g,
    f,
    o,
    tanhc,
    bid,
    layers_idx,
    num_layers,
    seq_length,
    run_device,
):
    n_x = x.shape[-1]
    n_h = h[0].shape[-1]
    T = x.shape[0]
    batch_size = x.shape[1]

    dx = torch.zeros((T, batch_size, n_x), device=x.device, dtype=x.dtype)

    # 双向LSTM需要分别处理前向和后向
    if bid == 2:
        # 拆分前向和后向的权重
        w_forward, w_backward = w[0], w[1]  # 前向权重
        # b_forward, b_backward = b[0], b[1]  # 前向权重
        # 拆分前向和后向的中间状态
        i_forward, i_backward = i[0], i[1]
        g_forward, g_backward = g[0], g[1]
        f_forward, f_backward = f[0], f[1]
        o_forward, o_backward = o[0], o[1]
        tanhc_forward, tanhc_backward = tanhc[0], tanhc[1]
        h_forward, h_backward = h[0], h[1]
        c_forward, c_backward = c[0], c[1]

        dy_forward, dy_backward = torch.chunk(dy, 2, dim=-1)
        dh_next_forward, dh_next_backward = torch.chunk(dh_next, 2, dim=0)
        dc_next_forward, dc_next_backward = torch.chunk(dc_next, 2, dim=0)
        init_h_forward, init_h_backward = torch.chunk(init_h, 2, dim=0)
        init_c_forward, init_c_backward = torch.chunk(init_c, 2, dim=0)

        # 前向传播的反向
        dW_forward, db_forward, dx_forward, dh_forward, dc_forward = _process_direction(
            x,
            w_forward,
            init_h_forward,
            init_c_forward,
            h_forward,
            c_forward,
            dy_forward,
            dh_next_forward[0],
            dc_next_forward[0],
            i_forward,
            g_forward,
            f_forward,
            o_forward,
            tanhc_forward,
            n_x,
            n_h,
            T,
            batch_size,
            True,
            seq_length,
            run_device,
        )

        # 后向传播的反向
        dW_backward, db_backward, dx_backward, dh_backward, dc_backward = (
            _process_direction(
                x,
                w_backward,
                init_h_backward,
                init_c_backward,
                h_backward,
                c_backward,
                dy_backward,
                dh_next_backward[0],
                dc_next_backward[0],
                i_backward,
                g_backward,
                f_backward,
                o_backward,
                tanhc_backward,
                n_x,
                n_h,
                T,
                batch_size,
                False,
                seq_length,
                run_device,
            )
        )

        # 合并结果
        dW = [dW_forward, dW_backward]
        db = [db_forward, db_backward]
        dx = dx_forward + dx_backward
        dh = torch.cat([dh_forward, dh_backward], dim=0)
        dc = torch.cat([dc_forward, dc_backward], dim=0)
    else:
        dW, db, dx, dh, dc = _process_direction(
            x,
            w[0],
            init_h,
            init_c,
            h[0],
            c[0],
            dy,
            dh_next[0],
            dc_next[0],
            i[0],
            g[0],
            f[0],
            o[0],
            tanhc[0],
            n_x,
            n_h,
            T,
            batch_size,
            True,
            seq_length,
            run_device,
        )
        dW = [dW]
        db = [db]

    return dW, db, dx, dh, dc


def _process_direction(
    x,
    w,
    init_h,
    init_c,
    h,
    c,
    dy,
    dh_next,
    dc_next,
    i,
    g,
    f,
    o,
    tanhc,
    n_x,
    n_h,
    T,
    batch_size,
    forward=True,
    seq_length=None,
    run_device=None,
):
    """处理单个方向的反向传播"""
    dx = torch.zeros((T, batch_size, n_x), device=x.device, dtype=x.dtype)
    all_dgates = []
    all_concat = []

    time_range = reversed(range(T)) if forward else range(T)

    for t in time_range:
        # 当前时间步的梯度
        x_t = x[t]
        i_t = i[t]
        g_t = g[t]
        f_t = f[t]
        o_t = o[t]
        tanhc_t = tanhc[t]
        if forward:
            # 正向LSTM：前一个状态是t-1
            if t == 0:
                c_prev = init_c[0]
                h_prev = init_h[0]
            else:
                c_prev = c[t - 1]
                h_prev = h[t - 1]
        else:
            # 反向LSTM：前一个状态是t+1（在序列意义上）
            if t == T - 1:
                c_prev = init_c[0]  # 反向LSTM的初始状态在序列末尾
                h_prev = init_h[0]
            else:
                c_prev = c[t + 1]  # 注意这里是t+1，不是t-1
                h_prev = h[t + 1]

        # 拼接输入和隐藏状态
        concat = torch.cat([x_t, h_prev], dim=1)
        all_concat.append(concat)

        # 计算梯度
        dh_total = dy[t] + dh_next
        temp_c = o_t * dh_total
        dc_t = (1 - tanhc_t**2) * temp_c + dc_next

        # 计算门控梯度
        temp_g = dc_t * i_t
        dg = temp_g * (1 - g_t**2) * seq_length[t]
        di = (1 - i_t) * g_t * temp_g * seq_length[t]
        df = (1 - f_t) * f_t * dc_t * c_prev * seq_length[t]
        do = temp_c * tanhc_t * (1 - o_t) * seq_length[t]
        # 合并门控梯度
        dgates = torch.cat([di, df, dg, do], dim=1)
        all_dgates.append(dgates)

        # 计算对concat的梯度
        if run_device == "cpu":
            dconcat = torch.matmul(dgates.to(torch.float64), w.to(torch.float64)).to(
                x.dtype
            )
        else:
            dconcat = torch.matmul(dgates, w)
        dh_prev = dconcat[:, n_x:]
        dx_t = dconcat[:, :n_x]

        # 计算前一细胞状态梯度
        dc_prev = dc_t * f_t
        # 保存输入梯度
        dx[t] = dx_t

        # 更新梯度
        dh_next = dh_prev + dh_next * (1 - seq_length[t])
        dc_next = dc_prev * seq_length[t] + dc_next * (1 - seq_length[t])

    # 计算权重和偏置梯度
    all_dgates_tensor = torch.cat(all_dgates, dim=0)
    all_concat_tensor = torch.cat(all_concat, dim=0)
    if run_device == "cpu":
        dW = torch.matmul(
            all_dgates_tensor.t().to(torch.float64), all_concat_tensor.to(torch.float64)
        ).to(x.dtype)
    else:
        dW = torch.matmul(all_dgates_tensor.t(), all_concat_tensor)
    db = all_dgates_tensor.sum(dim=0)

    return dW, db, dx, dh_next.unsqueeze(0), dc_next.unsqueeze(0)


def extract_lstm_params(params, num_layers, bidirectional, has_bias):
    """
    从PyTorch LSTM模型中提取参数
    """
    weights = []
    biases = []
    ori_dtype = params[0].dtype

    param_idx = 0
    for layer in range(num_layers):
        # 提取前向参数
        w_i_f = params[param_idx].t()  # 转置回 (input_size, 4*hidden_size)
        param_idx += 1
        w_h_f = params[param_idx].t()  # 转置回 (hidden_size, 4*hidden_size)
        param_idx += 1
        w_f = torch.cat([w_i_f, w_h_f], dim=0)
        weights.append(w_f.cpu())

        # 处理偏置
        if has_bias:
            b_i_f = params[param_idx]
            param_idx += 1
            b_h_f = params[param_idx]
            param_idx += 1
            b_f = (b_i_f.float() + b_h_f.float()).to(ori_dtype)
            biases.append(b_f.cpu())
        else:
            biases.append(None)

        # 如果是双向，提取反向参数
        if bidirectional:
            w_i_b = params[param_idx].t()
            param_idx += 1
            w_h_b = params[param_idx].t()
            param_idx += 1
            w_b = torch.cat([w_i_b, w_h_b], dim=0)
            weights.append(w_b.cpu())

            if has_bias:
                b_i_b = params[param_idx]
                param_idx += 1
                b_h_b = params[param_idx]
                param_idx += 1
                b_b = (b_i_b.float() + b_h_b.float()).to(ori_dtype)
                biases.append(b_b.cpu())
            else:
                biases.append(None)

    return weights, biases


def get_mask(batch, batch_sizes, h, max_len):
    """
    计算mask张量

    Args:
        input_tensor: 输入张量，形状为 [seq_len, batch, ...]
        batch_sizes: batch sizes张量
        h: 隐藏状态张量
        max_len: 最大序列长度

    Returns:
        mask: 掩码张量，形状为 [max_len, batch, hidden_size]
    """
    # 计算长度，输入预期已排序
    lens = []

    for i in range(batch):
        batch_sizes_temp = batch_sizes - i
        batch_sizes_bool = batch_sizes_temp > 0
        # 转换为int类型
        batch_sizes_int = batch_sizes_bool.to(torch.int)
        # 求和
        count_len = torch.sum(batch_sizes_int, dtype=torch.int)
        len_val = count_len.item()
        lens.append(len_val)

    # 将长度列表转换为张量并移动到设备
    length = torch.tensor(lens, dtype=torch.long)

    mask_list = []
    # 按时间轴切片
    for i in range(max_len):
        mask_temp1 = length > i
        # 重塑为 [1, batch, 1]
        mask_temp2 = mask_temp1.reshape(1, batch, 1)
        # 扩展mask到 [1, batch, hidden_size]
        mask_expand = mask_temp2.expand(1, batch, h.size(2))
        mask_list.append(mask_expand)

    # 在第0维拼接所有mask并转换为half精度
    mask = torch.cat(mask_list, dim=0).to(h.dtype)

    return mask


def get_batch_sizes(batch, time_step, lengths):
    # 计算batch_sizes
    batch_sizes = torch.zeros(time_step, dtype=torch.int64)

    last = batch - 1
    for ti in range(time_step):
        for bi in range(last, -1, -1):
            if lengths[bi] > ti:
                batch_sizes[ti] = bi + 1
                last = bi
                break

    return batch_sizes


@register("function_aclnnLstmBackward_data")
class AclnnLstmBackward(BaseApi):
    def init_by_input_data(self, input_data: InputDataset, with_output: bool = False):
        np.random.seed(1)
        torch.manual_seed(1)  # 固定每轮batchSizes
        num_layers = input_data.kwargs["numLayers"]
        bidirectional = input_data.kwargs["bidirectional"]
        has_bias = input_data.kwargs["hasBias"]
        params = input_data.kwargs["params"]
        weights_new, biases_new = extract_lstm_params(
            params, num_layers, bidirectional, has_bias
        )
        dh = input_data.kwargs["dh"]
        batch = dh.shape[1]
        time_step = input_data.kwargs["batchSizes"].shape[0]

        if time_step > 1:
            length_array = np.random.randint(1, time_step, batch).astype(np.int64)
            if batch > 0:
                max_index = np.random.randint(0, batch)
                length_array[max_index] = time_step
        else:
            length_array = np.ones(batch, dtype=np.int64)
        length_array = np.ones(batch, dtype=np.int64) * time_step
        # 转换为张量并降序排序
        length_tensor = torch.from_numpy(length_array)
        sorted_lengths, sort_indices = length_tensor.sort(descending=True)
        self.lengths = sorted_lengths
        batch_sizes = get_batch_sizes(batch, time_step, sorted_lengths)
        if self.device == "pyaclnn":
            torch.npu.synchronize
        input_data.kwargs["batchSizes"] = batch_sizes

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        output = []
        input = input_data.kwargs["input"]
        ori_input_shape = input.shape
        batch_sizes = input_data.kwargs["batchSizes"]
        init_hc_list = input_data.kwargs["hc"]
        params_list = input_data.kwargs["params"]
        dy = input_data.kwargs["dy"]
        dh_tensor = input_data.kwargs["dh"]
        dc_tensor = input_data.kwargs["dc"]
        i_list = input_data.kwargs["i"]
        j_list = input_data.kwargs["j"]
        f_list = input_data.kwargs["f"]
        o_list = input_data.kwargs["o"]
        h_list = input_data.kwargs["h"]
        c_list = input_data.kwargs["c"]
        tanhc_list = input_data.kwargs["tanhc"]
        num_layers = input_data.kwargs["numLayers"]
        init_h_tensor = init_hc_list[0]
        init_c_tensor = init_hc_list[1]
        bidirectional = input_data.kwargs["bidirectional"]
        bid = 2 if bidirectional else 1
        has_bias = input_data.kwargs["hasBias"]
        input_size = input.shape[-1]
        hidden_size = dh_tensor.shape[-1]
        batch = dh_tensor.shape[1]
        time_step = batch_sizes.shape[0]
        seq_length = get_mask(batch, batch_sizes, dh_tensor, time_step)
        # 空tensor，异常用例，跳过标杆
        case_expected_error_msg = self.task_result.case_config.expected_error_msg
        if 0 in input_data.kwargs["input"].shape or case_expected_error_msg in [
            "561002",
            "161002",
        ]:
            output = []
            dxOut = input
            dhPrevOut = init_hc_list[0]
            dcPrevOut = init_hc_list[1]
            output.append(dxOut)
            output.append(dhPrevOut)
            output.append(dcPrevOut)
            for t in params_list:
                output.append(t)

            return tuple(output)

        if self.device == "npu":
            seq_length = seq_length.npu()
        input = input.reshape([time_step, batch, input_size])

        if has_bias and bidirectional:
            params_num_per_layer = 8
        elif has_bias or bidirectional:
            params_num_per_layer = 4
        else:
            params_num_per_layer = 2
        dx_golden = dy.reshape([time_step, batch, hidden_size * bid])

        dw_result = []
        db_result = []
        dh_prev_result = []
        dc_prev_result = []

        for layers_idx in reversed(range(num_layers)):
            if layers_idx == 0:
                x = input
            elif layers_idx != 0 and bid == 2:
                x_list = h_list[bid * (layers_idx - 1) : bid * layers_idx]
                x = torch.concat(x_list, dim=-1)
            else:
                x = h_list[layers_idx - 1]

            wb = params_list[
                params_num_per_layer * layers_idx : params_num_per_layer
                * (layers_idx + 1)
            ]
            if has_bias and bidirectional:
                w_i_f = wb[0]
                w_h_f = wb[1]
                w_i_b = wb[4]
                w_h_b = wb[5]

                w_f = torch.concat([w_i_f, w_h_f], 1)
                w_b = torch.concat([w_i_b, w_h_b], 1)
                w = [w_f, w_b]
            elif has_bias and not bidirectional:
                w_i_f = wb[0]
                w_h_f = wb[1]
                w_f = torch.concat([w_i_f, w_h_f], 1)
                w = [w_f]
            elif not has_bias and bidirectional:
                w_i_f = wb[0]
                w_h_f = wb[1]
                w_i_b = wb[2]
                w_h_b = wb[3]
                w_f = torch.concat([w_i_f, w_h_f], 1)
                w_b = torch.concat([w_i_b, w_h_b], 1)
                w = [w_f, w_b]
            else:
                w_i_f = wb[0]
                w_h_f = wb[1]
                w_f = torch.concat([w_i_f, w_h_f], 1)
                w = [w_f]
            init_h = init_h_tensor[bid * layers_idx : bid * (layers_idx + 1)]
            init_c = init_c_tensor[bid * layers_idx : bid * (layers_idx + 1)]
            h = h_list[bid * layers_idx : bid * (layers_idx + 1)]
            c = c_list[bid * layers_idx : bid * (layers_idx + 1)]
            i = i_list[bid * layers_idx : bid * (layers_idx + 1)]
            j = j_list[bid * layers_idx : bid * (layers_idx + 1)]
            f = f_list[bid * layers_idx : bid * (layers_idx + 1)]
            o = o_list[bid * layers_idx : bid * (layers_idx + 1)]
            tanhc = tanhc_list[bid * layers_idx : bid * (layers_idx + 1)]

            dh = dh_tensor[bid * layers_idx : bid * (layers_idx + 1)]
            dc = dc_tensor[bid * layers_idx : bid * (layers_idx + 1)]
            dw_golden, db_golden, dx_golden, dh_prev_golden, dc_prev_golden = (
                golden_lstm_backward_bidirectional(
                    x,
                    w,
                    init_h,
                    init_c,
                    h,
                    c,
                    dx_golden,
                    dh,
                    dc,
                    i,
                    j,
                    f,
                    o,
                    tanhc,
                    bid,
                    layers_idx,
                    num_layers,
                    seq_length,
                    self.device,
                )
            )
            dw_result.append(dw_golden)
            db_result.append(db_golden)
            dh_prev_result.append(dh_prev_golden)
            dc_prev_result.append(dc_prev_golden)

        dw_result.reverse()
        db_result.reverse()
        dh_prev_result.reverse()
        dc_prev_result.reverse()

        dh_prev_golden = torch.concat(dh_prev_result, 0)
        dc_prev_golden = torch.concat(dc_prev_result, 0)
        output.append(dx_golden.reshape(ori_input_shape))
        output.append(dh_prev_golden)
        output.append(dc_prev_golden)

        for i in range(num_layers):
            input_size_cur = input_size if i == 0 else hidden_size * bid
            dwF = dw_result[i][0]
            dwFInput = dwF[:, 0:input_size_cur]
            dwFHidden = dwF[:, input_size_cur:]
            output.append(dwFInput)
            output.append(dwFHidden)
            if has_bias and bidirectional:
                dbF = db_result[i][0]
                output.append(dbF)
                output.append(dbF)

                dwB = dw_result[i][1]
                dwBInput = dwB[:, 0:input_size_cur]
                dwBHidden = dwB[:, input_size_cur:]
                output.append(dwBInput)
                output.append(dwBHidden)

                dbB = db_result[i][1]
                output.append(dbB)
                output.append(dbB)
            elif has_bias and not bidirectional:
                dbF = db_result[i][0]
                output.append(dbF)
                output.append(dbF)
            elif not has_bias and bidirectional:
                dwB = dw_result[i][1]
                dwBInput = dwB[:, 0:input_size_cur]
                dwBHidden = dwB[:, input_size_cur:]
                output.append(dwBInput)
                output.append(dwBHidden)

        return tuple(output)


@register("pyaclnn_aclnnLstmBackward_data")
class aclnnfunctionExecutor(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        dparams = []
        for i in range(3, len(self.task_result.output_info_list)):
            dparams.append(self.task_result.output_info_list[i])

        dx = self.task_result.output_info_list[0]
        dh = self.task_result.output_info_list[1]
        dc = self.task_result.output_info_list[2]

        self.task_result.output_info_list = [dx, dh, dc, dparams]

        input_args, output_packages = super().init_by_input_data(input_data)

        return input_args, output_packages

    def get_format(self, input_data: InputDataset, index=None, name=None):
        case_id = self.task_result.case_config.id
        case_expected_error_msg = self.task_result.case_config.expected_error_msg
        if case_id == 5 and case_expected_error_msg in ["561002", "161002"]:
            if name == "input":  # self为json中的name字段，此时处理self输入的format
                return AclFormat.ACL_FORMAT_FRACTAL_NZ
        if (
            name == "hc"
            or name == "dh"
            or name == "dc"
            or name == "i"
            or name == "j"
            or name == "f"
        ):
            return AclFormat.ACL_FORMAT_NCL
        if name == "o" or name == "h" or name == "c" or name == "tanhc":
            return AclFormat.ACL_FORMAT_NCL
        if index == 1 or index == 2:
            return AclFormat.ACL_FORMAT_NCL
        return AclFormat.ACL_FORMAT_ND
