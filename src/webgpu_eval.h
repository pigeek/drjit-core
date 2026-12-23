/*
    src/webgpu_eval.h -- Generation of WGSL code

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#pragma once

#include "common.h"
#include "eval.h"
#include "internal.h"
#include "strbuf.h"
#include "var.h"

#define fmt(fmt, ...)                                                          \
    buffer.fmt_webgpu(count_args(__VA_ARGS__), fmt_strlen(fmt), fmt,           \
                      ##__VA_ARGS__)
#define put(...) buffer.put(__VA_ARGS__)

/// Binding that holds the array behind a pointer
extern uint32_t jitc_webgpu_binding(const Variable *ptr);

/// Does a node perform an atomic operation on the array that 'dep[0]' points to?
extern bool jitc_webgpu_is_atomic(const Variable *v);

// Memory accesses (webgpu_scatter.cpp)
extern void jitc_webgpu_render_gather(const Variable *v);
extern void jitc_webgpu_render_scatter(const Variable *v, bool atomic);
extern void jitc_webgpu_render_scatter_inc(Variable *v);
extern void jitc_webgpu_render_scatter_exch(Variable *v);
extern void jitc_webgpu_render_scatter_cas(Variable *v);
extern void jitc_webgpu_render_bounds_check(const Variable *v);

// Local arrays (webgpu_array.cpp)
extern void jitc_webgpu_render_array(Variable *v);
extern void jitc_webgpu_render_array_load(const Variable *v);
extern void jitc_webgpu_render_array_store(const Variable *v);

// 64 bit integers (webgpu_int64.cpp)
extern bool jitc_webgpu_is_int64(const Variable *v);
extern void jitc_webgpu_render_int64(const Variable *v);
