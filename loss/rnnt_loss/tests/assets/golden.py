#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright 2018-2019, Mingkun Huang
# Modifications Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# Adapted from HawkAaron/warp-transducer, pytorch_binding/test/transducer_np.py
# https://github.com/HawkAaron/warp-transducer/tree/f546575109111c455354861a0567c8aa794208a2
# Modified for the RNNTLoss TTK golden interface and flat labels with a fixed batch stride.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np

__spec__ = {"RNNTLoss": "RNNTLossSpec"}


def forward_pass(log_probs, labels, blank):
    T, U, _ = log_probs.shape
    alphas = np.zeros((T, U), dtype=np.float32)

    for t in range(1, T):
        alphas[t, 0] = alphas[t - 1, 0] + log_probs[t - 1, 0, blank]

    for u in range(1, U):
        alphas[0, u] = alphas[0, u - 1] + log_probs[0, u - 1, labels[u - 1]]
    for t in range(1, T):
        for u in range(1, U):
            no_emit = alphas[t - 1, u] + log_probs[t - 1, u, blank]
            emit = alphas[t, u - 1] + log_probs[t, u - 1, labels[u - 1]]
            alphas[t, u] = np.logaddexp(emit, no_emit)

    loglike = alphas[T - 1, U - 1] + log_probs[T - 1, U - 1, blank]
    return alphas, loglike


def backward_pass(log_probs, labels, blank):
    T, U, _ = log_probs.shape
    betas = np.zeros((T, U), dtype=np.float32)
    betas[T - 1, U - 1] = log_probs[T - 1, U - 1, blank]

    for t in reversed(range(T - 1)):
        betas[t, U - 1] = betas[t + 1, U - 1] + log_probs[t, U - 1, blank]

    for u in reversed(range(U - 1)):
        betas[T - 1, u] = betas[T - 1, u + 1] + log_probs[T - 1, u, labels[u]]

    for t in reversed(range(T - 1)):
        for u in reversed(range(U - 1)):
            no_emit = betas[t + 1, u] + log_probs[t, u, blank]
            emit = betas[t, u + 1] + log_probs[t, u, labels[u]]
            betas[t, u] = np.logaddexp(emit, no_emit)

    return betas


def compute_gradient(log_probs, alphas, betas, labels, blank):
    T, U, _ = log_probs.shape
    grads = np.full(log_probs.shape, -float("inf"))
    log_like = betas[0, 0]

    grads[T - 1, U - 1, blank] = alphas[T - 1, U - 1]

    grads[: T - 1, :, blank] = alphas[: T - 1, :] + betas[1:, :]
    for u, label in enumerate(labels):
        grads[:, u, label] = alphas[:, u] + betas[:, u + 1]

    grads = -np.exp(grads + log_probs - log_like)
    return grads


def transduce(log_probs, labels, blank=0):
    alphas, ll_forward = forward_pass(log_probs, labels, blank)
    betas = backward_pass(log_probs, labels, blank)
    grads = compute_gradient(log_probs, alphas, betas, labels, blank)
    return -ll_forward, grads


def transduce_batch(log_probs, labels, flen, glen, blank=0):
    grads = np.zeros_like(log_probs)
    costs = []
    for b in range(log_probs.shape[0]):
        t = int(flen[b])
        u = int(glen[b]) + 1
        ll, g = transduce(log_probs[b, :t, :u, :], labels[b, : u - 1], blank)
        grads[b, :t, :u, :] = g
        costs.append(ll)
    return costs, grads


class RNNTLossSpec:
    @staticmethod
    def customize_inputs(acts, labels, input_lengths, label_lengths, **kwargs):
        if labels.ndim == 1:
            labels[:] = [1, 2, 1, 1]
            input_lengths[:] = [2, 2]
            # The second sample starts at offset 3 and has one stored label.
            label_lengths[:] = [2, 1]
            return acts, labels, input_lengths, label_lengths

        acts = acts - np.logaddexp.reduce(acts, axis=-1, keepdims=True)
        labels[:] = [[0, 1], [1, 0]]
        input_lengths[:] = [4, 3]
        label_lengths[:] = [2, 1]
        return acts, labels, input_lengths, label_lengths

    @staticmethod
    def golden(acts, labels, input_lengths, label_lengths, blank_label=0, **kwargs):
        if labels.ndim == 1:
            # The kernel uses a fixed per-sample stride even for flat labels.
            stride = acts.shape[2] - 1
            rows = np.zeros((acts.shape[0], stride), dtype=labels.dtype)
            for batch, count in enumerate(label_lengths):
                start = batch * stride
                rows[batch, :count] = labels[start : start + count]
            labels = rows
        costs, grads = transduce_batch(
            acts, labels, input_lengths, label_lengths, int(blank_label)
        )
        return [np.asarray(costs, dtype=np.float32), grads]
