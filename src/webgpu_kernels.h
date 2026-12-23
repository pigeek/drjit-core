/*
    src/webgpu_kernels.h -- Built-in kernels of the WebGPU backend

    All kernels process arrays of words in blocks of 'shape.x' entries. Shapes
    are launch parameters, so that a kernel is compiled once per operation and
    type.

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#pragma once

#include "internal.h"
#include "webgpu_wgsl.h"
#include <string>

/// A workgroup reduces or scans a chunk of this many entries..
constexpr uint32_t WebGPUChunkSize = 256;

/// ..or each of its threads handles a block of up to this size
constexpr uint32_t WebGPUSmallBlock = 8;

constexpr const char *webgpu_kernel_header = R"(
const lanes = 64u;
const chunk = 256u;
const small = 8u;
)";

/// Sorting processes this many bits of the keys at a time
constexpr uint32_t WebGPUDigitBits = 5;

/// Declare an associative operation on the bits of two values, and its identity
inline std::string webgpu_kernel_combine(VarType vt, ReduceOp op) {
    bool is_wide = vt == VarType::Int64 || vt == VarType::UInt64,
         is_signed = vt == VarType::Int64 || vt == VarType::Int32,
         is_float = vt == VarType::Float32;
    const char *helper = is_wide ? webgpu_wgsl_int64 : "",
               *identity, *result;

    switch (op) {
        case ReduceOp::Add:
            identity = is_wide ? "vec2u()" : "0u";
            result = is_wide ? "drjit_add64(a, b)" : is_float ? "drjit_fadd(a, b)" : "a + b";
            if (is_float)
                helper = webgpu_wgsl_fadd;
            break;

        case ReduceOp::Mul:
            identity = is_wide ? "vec2u(1u, 0u)" : is_float ? "0x3f800000u" : "1u";
            result = is_wide    ? "drjit_mul64(a, b)"
                     : is_float ? "bitcast<u32>(bitcast<f32>(a) * bitcast<f32>(b))"
                                : "a * b";
            break;

        case ReduceOp::Min:
            if (is_wide) {
                identity = is_signed ? "vec2u(0xffffffffu, 0x7fffffffu)" : "vec2u(0xffffffffu)";
                result = is_signed ? "select(b, a, drjit_lt64(a, b, true))"
                                   : "select(b, a, drjit_lt64(a, b, false))";
            } else if (is_float) {
                helper = webgpu_wgsl_fminmax;
                identity = "0x7f800000u";
                result = "drjit_fmin(a, b)";
            } else {
                identity = is_signed ? "0x7fffffffu" : "0xffffffffu";
                result = is_signed ? "u32(min(i32(a), i32(b)))" : "min(a, b)";
            }
            break;

        case ReduceOp::Max:
            if (is_wide) {
                identity = is_signed ? "vec2u(0u, 0x80000000u)" : "vec2u()";
                result = is_signed ? "select(a, b, drjit_lt64(a, b, true))"
                                   : "select(a, b, drjit_lt64(a, b, false))";
            } else if (is_float) {
                helper = webgpu_wgsl_fminmax;
                identity = "0xff800000u";
                result = "drjit_fmax(a, b)";
            } else {
                identity = is_signed ? "0x80000000u" : "0u";
                result = is_signed ? "u32(max(i32(a), i32(b)))" : "max(a, b)";
            }
            break;

        case ReduceOp::And:
            identity = is_wide ? "vec2u(0xffffffffu)" : "0xffffffffu";
            result = "a & b";
            break;

        default: // ReduceOp::Or
            identity = is_wide ? "vec2u()" : "0u";
            result = "a | b";
            break;
    }

    return std::string(helper) + "\nalias Value = " + (is_wide ? "vec2u" : "u32") +
           ";\nconst identity = " + identity +
           ";\nfn combine(a: Value, b: Value) -> Value { return " + result + "; }\n";
}

/// Reduce blocks. Wide blocks produce one result per chunk, which a further
/// launch can reduce.
inline std::string webgpu_kernel_reduce(VarType vt, ReduceOp op) {
    return webgpu_kernel_header + webgpu_kernel_combine(vt, op) + R"(
@group(0) @binding(0) var<storage, read> src: array<Value>;
@group(0) @binding(1) var<storage, read_write> dst: array<Value>;
// Block size, chunks per block, inputs, outputs
@group(0) @binding(2) var<uniform> shape: vec4u;
var<workgroup> partial: array<Value, lanes>;

@compute @workgroup_size(lanes)
fn main(@builtin(workgroup_id) id: vec3u, @builtin(num_workgroups) grid: vec3u,
        @builtin(local_invocation_index) lane: u32) {
    let group = id.y * grid.x + id.x;
    var value = identity;

    if (shape.x <= small) {
        let index = group * lanes + lane;
        if (index < shape.w) {
            let start = index * shape.x;
            let end = min(start + shape.x, shape.z);
            for (var i = start; i < end; i++) { value = combine(value, src[i]); }
            dst[index] = value;
        }
        return;
    }

    if (group >= shape.w) { return; }
    let block_start = group / shape.y * shape.x;
    let start = block_start + group % shape.y * chunk;
    let end = min(min(start + chunk, block_start + shape.x), shape.z);
    for (var i = start + lane; i < end; i += lanes) { value = combine(value, src[i]); }

    partial[lane] = value;
    for (var step = lanes / 2u; step > 0u; step /= 2u) {
        workgroupBarrier();
        if (lane < step) { partial[lane] = combine(partial[lane], partial[lane + step]); }
    }
    if (lane == 0u) { dst[group] = partial[0]; }
}
)";
}

/// Compute prefix reductions of blocks. Blocks with several chunks require the
/// reduction of the preceding chunks.
inline std::string webgpu_kernel_scan(VarType vt, ReduceOp op) {
    return webgpu_kernel_header + webgpu_kernel_combine(vt, op) + R"(
@group(0) @binding(0) var<storage, read> src: array<Value>;
@group(0) @binding(1) var<storage, read_write> dst: array<Value>;
@group(0) @binding(2) var<storage, read> preceding: array<Value>;
// Block size, chunks per block, inputs, flags (1: exclusive, 2: reverse)
@group(0) @binding(3) var<uniform> shape: vec4u;
var<workgroup> partial: array<Value, lanes>;

/// Position of the k-th entry of a range in scan order
fn position(start: u32, end: u32, k: u32) -> u32 {
    return select(start + k, end - 1u - k, (shape.w & 2u) != 0u);
}

@compute @workgroup_size(lanes)
fn main(@builtin(workgroup_id) id: vec3u, @builtin(num_workgroups) grid: vec3u,
        @builtin(local_invocation_index) lane: u32) {
    let group = id.y * grid.x + id.x;
    let exclusive = (shape.w & 1u) != 0u;
    let blocks = (shape.z - 1u) / shape.x + 1u;
    var sum = identity;

    if (shape.x <= small) {
        let index = group * lanes + lane;
        if (index < blocks) {
            let start = index * shape.x;
            let end = min(start + shape.x, shape.z);
            for (var k = 0u; k < end - start; k++) {
                let i = position(start, end, k);
                let next = combine(sum, src[i]);
                dst[i] = select(next, sum, exclusive);
                sum = next;
            }
        }
        return;
    }

    if (group >= blocks * shape.y) { return; }
    let block_start = group / shape.y * shape.x;
    let start = block_start + group % shape.y * chunk;
    let end = min(min(start + chunk, block_start + shape.x), shape.z);
    if (start >= end) { return; }

    // Each thread scans a few consecutive entries..
    const grain = chunk / lanes;
    var values: array<Value, grain>;
    for (var j = 0u; j < grain; j++) {
        let k = lane * grain + j;
        if (k < end - start) {
            let next = combine(sum, src[position(start, end, k)]);
            values[j] = select(next, sum, exclusive);
            sum = next;
        }
    }

    // ..and adds the total of the preceding threads and chunks.
    partial[lane] = sum;
    for (var step = 1u; step < lanes; step *= 2u) {
        workgroupBarrier();
        if (lane >= step) { sum = combine(sum, partial[lane - step]); }
        workgroupBarrier();
        partial[lane] = sum;
    }
    workgroupBarrier();
    var offset = identity;
    if (lane != 0u) { offset = partial[lane - 1u]; }
    if (shape.y > 1u) { offset = combine(offset, preceding[group]); }
    for (var j = 0u; j < grain; j++) {
        let k = lane * grain + j;
        if (k < end - start) { dst[position(start, end, k)] = combine(offset, values[j]); }
    }
}
)";
}

/// List the nonzero entries of a mask, given their inclusive prefix sum
inline std::string webgpu_kernel_compress() {
    return std::string(webgpu_kernel_header) + R"(
@group(0) @binding(0) var<storage, read> mask: array<u32>;
@group(0) @binding(1) var<storage, read_write> indices: array<u32>;
@group(0) @binding(2) var<storage, read> ranks: array<u32>;
@group(0) @binding(3) var<uniform> size: u32;

@compute @workgroup_size(lanes)
fn main(@builtin(workgroup_id) id: vec3u, @builtin(num_workgroups) grid: vec3u,
        @builtin(local_invocation_index) lane: u32) {
    let i = (id.y * grid.x + id.x) * lanes + lane;
    if (i < size && mask[i] != 0u) { indices[ranks[i] - 1u] = i; }
}
)";
}

/// Count how often each key occurs
inline std::string webgpu_kernel_histogram() {
    return std::string(webgpu_kernel_header) + R"(
@group(0) @binding(0) var<storage, read> keys: array<u32>;
@group(0) @binding(1) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> size: u32;

@compute @workgroup_size(lanes)
fn main(@builtin(workgroup_id) id: vec3u, @builtin(num_workgroups) grid: vec3u,
        @builtin(local_invocation_index) lane: u32) {
    let i = (id.y * grid.x + id.x) * lanes + lane;
    if (i < size) { atomicAdd(&counts[keys[i]], 1u); }
}
)";
}

/// Pass of a stable radix sort that permutes the entries of each block. Each
/// thread owns a tile of 'lanes' consecutive entries and one counter per digit.
/// The counters are stored by digit. Their exclusive prefix sum within a block
/// yields the position where the thread writes its first entry of each digit.
inline std::string webgpu_kernel_sort(bool count) {
    return std::string(webgpu_kernel_header) + "const digit_bits = " +
           std::to_string(WebGPUDigitBits) + R"(u;
@group(0) @binding(0) var<storage, read> keys: array<u32>;
@group(0) @binding(1) var<storage, read_write> counters: array<u32>;
@group(0) @binding(2) var<storage, read> order: array<u32>;
)" + (count ? "@group(0) @binding(3) var<uniform> shape: vec4u;\n"
            : "@group(0) @binding(3) var<storage, read_write> perm: array<u32>;\n"
              "@group(0) @binding(4) var<uniform> shape: vec4u;\n") + R"(
// Block size, tiles per block, inputs, position of the digit

@compute @workgroup_size(lanes)
fn main(@builtin(workgroup_id) id: vec3u, @builtin(num_workgroups) grid: vec3u,
        @builtin(local_invocation_index) lane: u32) {
    let tile = (id.y * grid.x + id.x) * lanes + lane;
    let block = tile / shape.y;
    let block_start = block * shape.x;
    let start = block_start + tile % shape.y * lanes;
    let end = min(min(start + lanes, block_start + shape.x), shape.z);
    for (var i = start; i < end; i++) {
        var entry = i;
        if (shape.w != 0u) { entry = order[i]; }
        let digit = extractBits(keys[entry], shape.w, digit_bits);
        let counter = ((block << digit_bits) + digit) * shape.y + tile % shape.y;
)" + (count ? "" : "        perm[block_start + counters[counter]] = entry;\n") + R"(
        counters[counter]++;
    }
}
)";
}
