/*
    src/webgpu_ts.cpp -- ThreadState specialization for the WebGPU backend

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#include "webgpu_ts.h"
#include "webgpu_kernels.h"
#include "log.h"
#include "op.h"
#include "util.h"
#include "var.h"
#include <deque>

static_assert(WebGPUGroupSize == 64 && WebGPUChunkSize == 256 && WebGPUSmallBlock == 8,
              "Must match webgpu_kernel_header");

ThreadState *jitc_webgpu_thread_state() { return new WebGPUThreadState(); }

// ----------------------------------------------------------------------------
// Kernel launches
// ----------------------------------------------------------------------------

/// Kernel parameter while preparing a launch
struct WebGPUParam {
    WebGPUArray *array;
    void *ptr;
    bool read, write;
    /// Does the array only exist on the host?
    bool host;
};

/// Launch a kernel whose parameters share bindings
static void webgpu_launch_shared(WGPUComputePipeline pipeline, WebGPUGrid grid,
                                 const WebGPULayout &layout, const std::vector<WebGPUParam> &params,
                                 const std::vector<uint32_t> &uniforms) {
    std::vector<WebGPUBufferRef> buffers;
    std::vector<WebGPUBinding> bindings;
    for (const WebGPULayout::Binding &b : layout.bindings) {
        size_t bytes = (size_t) b.words * 4;
        buffers.push_back(jitc_webgpu_alloc(bytes));
        bindings.push_back({ buffers.back().get(), bytes });
    }

    auto offset = [&](size_t i) { return (uint64_t) layout.slots[i].start * 4; };
    auto shared = [&](size_t i) { return buffers[layout.slots[i].binding].get(); };

    jitc_webgpu_submit([&](WGPUCommandEncoder encoder) {
        for (size_t i = 0; i < params.size(); ++i)
            if (params[i].read)
                wgpuCommandEncoderCopyBufferToBuffer(encoder, params[i].array->buffer.get(), 0,
                                                     shared(i), offset(i),
                                                     params[i].array->bytes());
    });
    jitc_webgpu_dispatch(pipeline, grid, bindings, uniforms);
    jitc_webgpu_submit([&](WGPUCommandEncoder encoder) {
        for (size_t i = 0; i < params.size(); ++i)
            if (params[i].write)
                wgpuCommandEncoderCopyBufferToBuffer(encoder, shared(i), offset(i),
                                                     params[i].array->buffer.get(), 0,
                                                     params[i].array->bytes());
    });
}

Task *WebGPUThreadState::launch(Kernel kernel, KernelKey &, XXH128_hash_t, uint32_t size,
                                std::vector<void *> &kernel_params,
                                const std::vector<uint32_t> &kernel_param_ids,
                                KernelHistoryEntry *kernel_history_entry) {
    WebGPULayout layout(kernel_params.size());
    std::vector<WebGPUParam> params;
    std::vector<uint32_t> uniforms{ size };
    std::deque<WebGPUArray> snapshots;

    for (size_t i = 0; i < kernel_params.size(); ++i) {
        const Variable *v = jitc_var(kernel_param_ids[i]);
        bool target = (VarType) v->type == VarType::Pointer,
             write  = kernel.param_info[i].write,
             output = write && !target;
        if (target)
            v = jitc_var(v->dep[3]);

        VarType vt = (VarType) v->type;
        uint32_t lanes = output ? size : v->size;
        size_t count = jitc_array_bytes((uint64_t) lanes * (v->is_array() ? v->array_length : 1), 1);

        WebGPUParam p{ nullptr, kernel_params[i], !output, write, false };
        p.array = output ? &jitc_webgpu_adopt(p.ptr, jitc_webgpu_alloc_array(count, vt))
                         : jitc_webgpu_find(p.ptr);
        if (!p.array) {
            // The host can change this memory at any time. Use its current contents.
            if (write)
                jitc_webgpu_check_sync("Writing to host memory");
            p.host = true;
            p.array = &snapshots.emplace_back(jitc_webgpu_alloc_array(count, vt));
            jitc_webgpu_upload(*p.array, p.ptr);
        } else if (p.array->host_bytes != count * type_size[(int) vt]) {
            jitc_raise("jit_webgpu_launch(): r%u has an unexpected size", kernel_param_ids[i]);
        }
        params.push_back(p);

        layout.add((WebGPUAccess) kernel.param_info[i].kind, p.array->bytes() / 4);
        uniforms.push_back(layout.slots.back().start);
        uniforms.push_back(lanes);
    }

    WGPUComputePipeline pipeline = (WGPUComputePipeline) kernel.data;
    WebGPUGrid grid = jitc_webgpu_grid(ceil_div(size, WebGPUGroupSize));
    if (layout.shared) {
        webgpu_launch_shared(pipeline, grid, layout, params, uniforms);
    } else {
        std::vector<WebGPUBinding> bindings;
        for (const WebGPUParam &p : params)
            bindings.push_back({ p.array->buffer.get(), p.array->bytes() });
        jitc_webgpu_dispatch(pipeline, grid, bindings, uniforms);
    }

    for (const WebGPUParam &p : params) {
        if (!p.write)
            continue;
        p.array->host_valid = false;
        if (p.host)
            jitc_webgpu_download(p.ptr, *p.array);
    }

    if (kernel_history_entry)
        state.kernel_history.append(*kernel_history_entry);

    return nullptr;
}

// ----------------------------------------------------------------------------
// Memory operations. The core only uses these for small amounts of data.
// ----------------------------------------------------------------------------

void WebGPUThreadState::memcpy(void *dst, const void *src, size_t size) {
    jitc_webgpu_to_host(dst, size, /*write=*/true);
    jitc_webgpu_peek(dst, src, size);
}

void WebGPUThreadState::memcpy_async(void *dst, const void *src, size_t size) {
    memcpy(dst, src, size);
}

void WebGPUThreadState::poke(void *dst, const void *src, uint32_t size) {
    jitc_log(Debug, "jit_poke(" DRJIT_PTR ", size=%u)", (uintptr_t) dst, size);
    jitc_webgpu_poke(dst, src, size);
}

void WebGPUThreadState::memset_async(void *ptr, uint32_t size, uint32_t isize, const void *src) {
    jitc_webgpu_to_host(ptr, (size_t) size * isize, /*write=*/true);
    for (size_t i = 0; i < size; ++i)
        ::memcpy((uint8_t *) ptr + i * isize, src, isize);
}

void WebGPUThreadState::enqueue_host_func(void (*callback)(void *), void *payload) {
    jitc_webgpu_sync();
    callback(payload);
}

// ----------------------------------------------------------------------------
// Built-in kernels
// ----------------------------------------------------------------------------

/// Size of an array entry on the device
static uint32_t webgpu_entry_bytes(VarType vt) {
    return vt == VarType::Bool ? 4 : type_size[(int) vt];
}

/// Temporary array
struct WebGPUTemporary {
    WebGPUBufferRef buffer;
    size_t bytes;

    explicit WebGPUTemporary(uint64_t size, VarType vt = VarType::UInt32)
        : bytes(jitc_array_bytes(size, webgpu_entry_bytes(vt))) {
        buffer = jitc_webgpu_alloc(bytes);
    }

    operator WebGPUBinding() const { return { buffer.get(), bytes }; }
};

/// Input of a built-in kernel
struct WebGPUInput {
    WebGPUArray snapshot;
    WebGPUBinding binding;

    WebGPUInput(const void *ptr, uint32_t size, VarType vt) {
        const WebGPUArray *array = jitc_webgpu_find(ptr);
        if (!array || array->host_bytes < (size_t) size * type_size[(int) vt]) {
            snapshot = jitc_webgpu_alloc_array(size, vt);
            jitc_webgpu_to_host(ptr, snapshot.host_bytes, /*write=*/false);
            jitc_webgpu_upload(snapshot, ptr);
            array = &snapshot;
        }
        binding = { array->buffer.get(), (size_t) size * webgpu_entry_bytes(vt) };
    }

    operator WebGPUBinding() const { return binding; }
};

/// Call 'func' with a binding for the output of a built-in kernel. A launch
/// cannot read and write the same buffer, hence operations that work in place
/// need another one.
template <typename Func>
static void webgpu_write(const void *in, void *out, uint32_t size, VarType vt, Func func) {
    WebGPUArray *array = jitc_webgpu_find(out);
    if (array && in != out) {
        func(WebGPUBinding{ array->buffer.get(), array->bytes() });
        array->host_valid = false;
        return;
    }

    if (!array)
        jitc_webgpu_check_sync("Writing to host memory");
    WebGPUTemporary result(size, vt);
    func(result);
    if (array) {
        jitc_webgpu_copy_buffer(result.buffer.get(), 0, array->buffer.get(), result.bytes);
        array->host_valid = false;
    } else {
        jitc_webgpu_to_host(out, result.bytes, /*write=*/true);
        jitc_webgpu_read(out, result.buffer.get(), 0, result.bytes);
    }
}

/// Launch a built-in kernel that processes 'size' entries
static void webgpu_launch_builtin(KernelType type, const std::string &source, uint32_t size,
                                  uint32_t groups, const std::vector<WebGPUBinding> &bindings,
                                  const std::vector<uint32_t> &shape) {
    auto [it, compile] = jitc_webgpu_device().builtins.try_emplace(source);
    WebGPUBuiltin &builtin = it->second;
    if (compile) {
        Kernel kernel{};
        jitc_webgpu_compile(source.c_str(), kernel);
        builtin.pipeline.reset((WGPUComputePipeline) kernel.data);
        builtin.hash = hash_kernel(source.c_str(), source.size(), JitBackend::WebGPU);
    }
    jitc_webgpu_dispatch(builtin.pipeline.get(), jitc_webgpu_grid(groups), bindings, shape);

    if (jitc_flag(JitFlag::KernelHistory)) {
        KernelHistoryEntry e{};
        e.backend = JitBackend::WebGPU;
        e.type = type;
        e.size = size;
        e.input_count = (uint32_t) bindings.size() - 1;
        e.output_count = 1;
        e.cache_hit = !compile;
        e.hash[0] = builtin.hash.low64;
        e.hash[1] = builtin.hash.high64;
        e.ir = strdup(source.c_str());
        state.kernel_history.append(e);
    }
}

static void webgpu_check_reduction(const char *name, VarType vt, ReduceOp op) {
    bool bitwise = op == ReduceOp::And || op == ReduceOp::Or;
    if (!jitc_webgpu_supports(vt) || vt == VarType::Bool || op == ReduceOp::Identity ||
        (vt == VarType::Float32 && bitwise))
        jitc_raise("%s(): the WebGPU backend does not support reductions of type '%s' with the "
                   "operation '%s'", name, type_name[(int) vt], red_name[(int) op]);
}

/// Number of workgroups that process blocks, or their chunks
static uint32_t webgpu_block_groups(uint32_t blocks, uint32_t block_size, uint32_t chunks) {
    return block_size <= WebGPUSmallBlock ? ceil_div(blocks, WebGPUGroupSize) : blocks * chunks;
}

/// Reduce blocks once, with one output per chunk
static void webgpu_reduce_chunks(VarType vt, ReduceOp op, uint32_t size, uint32_t block_size,
                                 WebGPUBinding src, WebGPUBinding dst) {
    uint32_t blocks = ceil_div(size, block_size), chunks = ceil_div(block_size, WebGPUChunkSize);
    webgpu_launch_builtin(KernelType::BlockReduce, webgpu_kernel_reduce(vt, op), size,
                          webgpu_block_groups(blocks, block_size, chunks), { src, dst },
                          { block_size, chunks, size, blocks * chunks });
}

static void webgpu_scan(VarType vt, ReduceOp op, uint32_t size, uint32_t block_size, bool exclusive,
                        bool reverse, WebGPUBinding src, WebGPUBinding dst) {
    uint32_t blocks = ceil_div(size, block_size), chunks = ceil_div(block_size, WebGPUChunkSize);
    auto launch = [&](WebGPUBinding preceding) {
        webgpu_launch_builtin(KernelType::BlockPrefixReduce, webgpu_kernel_scan(vt, op), size,
                              webgpu_block_groups(blocks, block_size, chunks),
                              { src, dst, preceding },
                              { block_size, chunks, size, (uint32_t) exclusive | (reverse ? 2u : 0u) });
    };

    if (chunks == 1) {
        launch(src); // Not accessed
        return;
    }

    WebGPUTemporary totals((uint64_t) blocks * chunks, vt),
                    preceding((uint64_t) blocks * chunks, vt);
    webgpu_reduce_chunks(vt, op, size, block_size, src, totals);
    webgpu_scan(vt, op, blocks * chunks, chunks, /*exclusive=*/true, reverse, totals, preceding);
    launch(preceding);
}

static void webgpu_block_reduce(VarType vt, ReduceOp op, uint32_t size, uint32_t block_size,
                                const void *in, void *out) {
    WebGPUInput input(in, size, vt);
    webgpu_write(in, out, ceil_div(size, block_size), vt, [&](WebGPUBinding dst) {
        // Reduce the totals of the chunks until one per block remains
        WebGPUBinding src = input;
        std::deque<WebGPUTemporary> totals;
        while (block_size > WebGPUChunkSize) {
            uint32_t chunks = ceil_div(block_size, WebGPUChunkSize),
                     count = ceil_div(size, block_size) * chunks;
            totals.emplace_back(count, vt);
            webgpu_reduce_chunks(vt, op, size, block_size, src, totals.back());
            src = totals.back();
            size = count;
            block_size = chunks;
        }
        webgpu_reduce_chunks(vt, op, size, block_size, src, dst);
    });
}

void WebGPUThreadState::block_reduce(VarType vt, ReduceOp op, uint32_t size, uint32_t block_size,
                                     const void *in, void *out) {
    if (size == 0)
        return;
    webgpu_check_reduction("jit_block_reduce", vt, op);
    if (block_size == 0 || block_size > size)
        jitc_raise("jit_block_reduce(): invalid block size (size=%u, block_size=%u)", size,
                   block_size);
    jitc_log(Debug, "jit_block_reduce(" DRJIT_PTR " -> " DRJIT_PTR ", type=%s, op=%s, size=%u, "
             "block_size=%u)", (uintptr_t) in, (uintptr_t) out, type_name[(int) vt],
             red_name[(int) op], size, block_size);

    webgpu_block_reduce(vt, op, size, block_size, in, out);
}

void WebGPUThreadState::block_reduce_bool(uint8_t *values, uint32_t size, uint8_t *out,
                                          ReduceOp op) {
    jitc_log(Debug, "jit_%s(" DRJIT_PTR ", size=%u)", op == ReduceOp::Or ? "any" : "all",
             (uintptr_t) values, size);

    if (jitc_webgpu_find(out)) {
        webgpu_block_reduce(VarType::Bool, op, size, size, values, out);
    } else {
        uint32_t result;
        webgpu_block_reduce(VarType::Bool, op, size, size, values, &result);
        memset(out, (int) result, 4); // The caller combines four entries
    }
}

void WebGPUThreadState::block_prefix_reduce(VarType vt, ReduceOp op, uint32_t size,
                                            uint32_t block_size, bool exclusive, bool reverse,
                                            const void *in, void *out) {
    if (size == 0)
        return;
    webgpu_check_reduction("jit_block_prefix_reduce", vt, op);
    if (block_size == 0 || block_size > size)
        jitc_raise("jit_block_prefix_reduce(): invalid block size (size=%u, block_size=%u)", size,
                   block_size);
    jitc_log(Debug, "jit_block_prefix_reduce(" DRJIT_PTR " -> " DRJIT_PTR ", type=%s, op=%s, "
             "size=%u, block_size=%u, exclusive=%i, reverse=%i)", (uintptr_t) in, (uintptr_t) out,
             type_name[(int) vt], red_name[(int) op], size, block_size, exclusive, reverse);

    WebGPUInput input(in, size, vt);
    webgpu_write(in, out, size, vt, [&](WebGPUBinding dst) {
        webgpu_scan(vt, op, size, block_size, exclusive, reverse, input, dst);
    });
}

/// Return the indices of the nonzero entries of a mask on the device
static WebGPUArray webgpu_compress(const uint8_t *in, uint32_t size) {
    jitc_webgpu_check_sync("Compressing a mask");

    WebGPUInput mask(in, size, VarType::Bool);
    WebGPUTemporary ranks(size);
    webgpu_scan(VarType::UInt32, ReduceOp::Add, size, size, /*exclusive=*/false,
                /*reverse=*/false, mask, ranks);

    uint32_t count = 0;
    jitc_webgpu_read(&count, ranks.buffer.get(), ranks.bytes - 4, 4);
    if (count == 0)
        return WebGPUArray{};

    WebGPUArray indices = jitc_webgpu_alloc_array(count, VarType::UInt32);
    webgpu_launch_builtin(KernelType::Compress, webgpu_kernel_compress(), size,
                          ceil_div(size, WebGPUGroupSize),
                          { mask, { indices.buffer.get(), indices.bytes() }, ranks }, { size });
    return indices;
}

uint32_t WebGPUThreadState::compress(const uint8_t *in, uint32_t size, uint32_t *out) {
    if (size == 0)
        return 0;
    WebGPUArray indices = webgpu_compress(in, size);
    if (indices.buffer) {
        jitc_webgpu_to_host(out, indices.host_bytes, /*write=*/true);
        jitc_webgpu_download(out, indices);
    }
    return indices.buffer ? (uint32_t) (indices.host_bytes / sizeof(uint32_t)) : 0;
}

/// Compute the permutation that sorts each block by its keys
static void webgpu_sort(WebGPUBinding keys, uint32_t size, uint32_t block_size,
                        uint32_t bucket_count, WebGPUBinding dst) {
    uint32_t blocks = ceil_div(size, block_size), tiles = ceil_div(block_size, WebGPUGroupSize),
             groups = ceil_div(blocks * tiles, WebGPUGroupSize);
    uint64_t block_counters = (uint64_t) tiles << WebGPUDigitBits,
             counters = blocks * block_counters;

    uint32_t passes = 1;
    while (passes * WebGPUDigitBits < 32 && (bucket_count - 1) >> (passes * WebGPUDigitBits))
        passes++;

    std::deque<WebGPUTemporary> perms;
    WebGPUBinding order = keys; // Not accessed by the first pass
    for (uint32_t pass = 0; pass < passes; ++pass) {
        std::vector<uint32_t> shape{ block_size, tiles, size, pass * WebGPUDigitBits };

        WebGPUTemporary counts(counters), starts(counters);
        webgpu_launch_builtin(KernelType::MkPerm, webgpu_kernel_sort(/*count=*/true), size, groups,
                              { keys, counts, order }, shape);
        webgpu_scan(VarType::UInt32, ReduceOp::Add, (uint32_t) counters, (uint32_t) block_counters,
                    /*exclusive=*/true, /*reverse=*/false, counts, starts);

        WebGPUBinding perm = pass + 1 < passes ? perms.emplace_back(size) : dst;
        webgpu_launch_builtin(KernelType::MkPerm, webgpu_kernel_sort(/*count=*/false), size, groups,
                              { keys, starts, order, perm }, shape);
        order = perm;
    }
}

uint32_t WebGPUThreadState::block_mkperm(const uint32_t *values, uint32_t size, uint32_t block_size,
                                         uint32_t bucket_count, uint32_t *perm, uint32_t *offsets) {
    if (size == 0)
        return 0;
    if (block_size == 0 || bucket_count == 0)
        jitc_fail("jit_block_mkperm(): block_size and bucket_count cannot be zero!");
    if (offsets && block_size < size)
        jitc_raise("jit_block_mkperm(): offsets require a single block");
    if (offsets)
        jitc_webgpu_check_sync("Computing the size of each bucket");

    jitc_log(Debug, "jit_block_mkperm(" DRJIT_PTR ", size=%u, block_size=%u, bucket_count=%u)",
             (uintptr_t) values, size, block_size, bucket_count);

    WebGPUInput keys(values, size, VarType::UInt32);
    webgpu_write(values, perm, size, VarType::UInt32, [&](WebGPUBinding dst) {
        webgpu_sort(keys, size, std::min(block_size, size), bucket_count, dst);
    });
    if (!offsets)
        return 0;

    WebGPUTemporary histogram(bucket_count);
    webgpu_launch_builtin(KernelType::MkPerm, webgpu_kernel_histogram(), size,
                          ceil_div(size, WebGPUGroupSize), { keys, histogram }, { size });
    std::vector<uint32_t> counts(bucket_count);
    jitc_webgpu_read(counts.data(), histogram.buffer.get(), 0, histogram.bytes);

    uint32_t unique_count = 0, start = 0;
    for (uint32_t i = 0; i < bucket_count; ++i) {
        if (counts[i] == 0)
            continue;
        uint32_t *entry = offsets + 4 * unique_count++;
        entry[0] = i;
        entry[1] = start;
        entry[2] = counts[i];
        entry[3] = 0;
        start += counts[i];
    }
    return unique_count;
}

// ----------------------------------------------------------------------------
// Operations on variables
// ----------------------------------------------------------------------------

uint32_t jitc_webgpu_var_compress(const uint8_t *in, uint32_t size) {
    WebGPUArray indices = webgpu_compress(in, size);
    if (!indices.buffer)
        return 0;

    size_t bytes = indices.host_bytes;
    void *ptr = jitc_malloc(JitBackend::WebGPU, bytes);
    Ref result = steal(jitc_var_mem_map(JitBackend::WebGPU, VarType::UInt32, ptr,
                                        bytes / sizeof(uint32_t), /*free=*/1));
    jitc_webgpu_adopt(ptr, std::move(indices));
    return result.release();
}

// ----------------------------------------------------------------------------
// Unsupported operations
// ----------------------------------------------------------------------------

[[noreturn]] static void webgpu_unsupported(const char *name) {
    jitc_raise("%s(): the WebGPU backend does not support this operation", name);
}

void WebGPUThreadState::reduce_dot(VarType, const void *, const void *, uint32_t, void *) {
    webgpu_unsupported("jit_reduce_dot");
}

void WebGPUThreadState::batched_gemm(VarType, bool, bool, uint32_t, uint32_t, uint32_t,
                                     const GemmBatch *, const void *, const void *, void *) {
    webgpu_unsupported("jit_batched_gemm");
}

void WebGPUThreadState::aggregate(void *, AggregationEntry *, uint32_t) {
    webgpu_unsupported("jit_aggregate");
}

void WebGPUThreadState::coop_vec_pack(uint32_t, const void *, const MatrixDescr *, void *,
                                      const MatrixDescr *) {
    webgpu_unsupported("jit_coop_vec_pack");
}
