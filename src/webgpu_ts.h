/*
    src/webgpu_ts.h -- ThreadState specialization for the WebGPU backend

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#pragma once

#include "webgpu_core.h"

struct WebGPUThreadState final : ThreadState {
    WebGPUThreadState() { device = WebGPUDeviceID; }

    Task *launch(Kernel kernel, KernelKey &key, XXH128_hash_t hash, uint32_t size,
                 std::vector<void *> &kernel_params, const std::vector<uint32_t> &kernel_param_ids,
                 KernelHistoryEntry *kernel_history_entry) override;

    void memset_async(void *ptr, uint32_t size, uint32_t isize, const void *src) override;
    void memcpy(void *dst, const void *src, size_t size) override;
    void memcpy_async(void *dst, const void *src, size_t size) override;
    void poke(void *dst, const void *src, uint32_t size) override;

    void block_reduce(VarType vt, ReduceOp op, uint32_t size, uint32_t block_size, const void *in,
                      void *out) override;
    void block_reduce_bool(uint8_t *values, uint32_t size, uint8_t *out, ReduceOp op) override;
    void block_prefix_reduce(VarType vt, ReduceOp op, uint32_t size, uint32_t block_size,
                             bool exclusive, bool reverse, const void *in, void *out) override;
    uint32_t compress(const uint8_t *in, uint32_t size, uint32_t *out) override;
    uint32_t block_mkperm(const uint32_t *values, uint32_t size, uint32_t block_size,
                          uint32_t bucket_count, uint32_t *perm, uint32_t *offsets) override;

    void enqueue_host_func(void (*callback)(void *), void *payload) override;

    // Operations that the backend does not support yet
    void reduce_dot(VarType, const void *, const void *, uint32_t, void *) override;
    void batched_gemm(VarType, bool, bool, uint32_t, uint32_t, uint32_t, const GemmBatch *,
                      const void *, const void *, void *) override;
    void aggregate(void *, AggregationEntry *, uint32_t) override;
    void coop_vec_pack(uint32_t, const void *, const MatrixDescr *, void *,
                       const MatrixDescr *) override;
};
