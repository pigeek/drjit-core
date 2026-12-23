/*
    src/webgpu_scatter.cpp -- WebGPU gather/scatter code generation

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#include "webgpu_eval.h"
#include "log.h"
#include "op.h"
#include "webgpu_wgsl.h"

/// Type of an atomic array. The minimum and maximum depend on the sign.
static const char *jitc_webgpu_atomic_type(const Variable *ptr) {
    return (VarType) jitc_var(ptr->dep[3])->type == VarType::Int32 ? "i32" : "u32";
}

/// Open a block that only runs for enabled threads with a valid index
static void jitc_webgpu_render_guard(const Variable *ptr, const Variable *index,
                                     const Variable *mask) {
    fmt("if ($v && $v < size_$o()) {\n", mask, index, ptr);
}

bool jitc_webgpu_is_atomic(const Variable *v) {
    switch ((VarKind) v->kind) {
        case VarKind::BoundsCheck:
        case VarKind::ScatterInc:
        case VarKind::ScatterExch:
        case VarKind::ScatterCAS:
            return true;
        case VarKind::Scatter:
            return (ReduceOp) (uint32_t) v->literal != ReduceOp::Identity;
        default:
            return false;
    }
}

void jitc_webgpu_render_gather(const Variable *v) {
    const Variable *ptr   = jitc_var(v->dep[0]),
                   *index = jitc_var(v->dep[1]),
                   *mask  = jitc_var(v->dep[2]);

    fmt("var $v: $t;\n", v, v);
    jitc_webgpu_render_guard(ptr, index, mask);
    fmt("$v = load_$o($v);\n}\n", v, ptr, index);
}

void jitc_webgpu_render_scatter(const Variable *v, bool atomic) {
    const Variable *ptr   = jitc_var(v->dep[0]),
                   *value = jitc_var(v->dep[1]),
                   *index = jitc_var(v->dep[2]),
                   *mask  = jitc_var(v->dep[3]);
    ReduceOp op = (ReduceOp) (uint32_t) v->literal;
    uint32_t binding = atomic ? jitc_webgpu_binding(ptr) : 0;

    jitc_webgpu_render_guard(ptr, index, mask);
    if (op == ReduceOp::Identity) {
        fmt("store_$o($v, $v);\n", ptr, index, value);
    } else if (jitc_is_float(value)) {
        // Retry until no other thread has changed the value in the meantime
        jitc_register_global(op == ReduceOp::Add ? webgpu_wgsl_fadd : webgpu_wgsl_fminmax);
        const char *fn = op == ReduceOp::Add ? "drjit_fadd"
                       : op == ReduceOp::Min ? "drjit_fmin"
                                             : "drjit_fmax";
        fmt("let j = at_$o($v);\n"
            "var old = atomicLoad(&b$u[j]);\n"
            "loop {\n"
            "let updated = $s(old, bitcast<u32>($v));\n"
            "if (updated == old) { break; }\n"
            "let result = atomicCompareExchangeWeak(&b$u[j], old, updated);\n"
            "if (result.exchanged) { break; }\n"
            "old = result.old_value;\n"
            "}\n",
            ptr, index, binding, fn, value, binding);
    } else {
        const char *fn = op == ReduceOp::Add ? "atomicAdd"
                       : op == ReduceOp::Min ? "atomicMin"
                       : op == ReduceOp::Max ? "atomicMax"
                       : op == ReduceOp::And ? "atomicAnd"
                                             : "atomicOr";
        fmt("$s(&b$u[at_$o($v)], $v);\n", fn, binding, ptr, index, value);
    }
    put("}\n");
}

void jitc_webgpu_render_scatter_inc(Variable *v) {
    const Variable *ptr   = jitc_var(v->dep[0]),
                   *index = jitc_var(v->dep[1]),
                   *mask  = jitc_var(v->dep[2]);
    v->consumed = 1;

    fmt("var $v: u32;\n", v);
    jitc_webgpu_render_guard(ptr, index, mask);
    fmt("$v = atomicAdd(&b$u[at_$o($v)], 1u);\n}\n", v, jitc_webgpu_binding(ptr), ptr, index);
}

void jitc_webgpu_render_scatter_exch(Variable *v) {
    const Variable *ptr   = jitc_var(v->dep[0]),
                   *value = jitc_var(v->dep[1]),
                   *index = jitc_var(v->dep[2]),
                   *mask  = jitc_var(v->dep[3]);
    v->consumed = 1;

    fmt("var $v: $t;\n", v, value);
    jitc_webgpu_render_guard(ptr, index, mask);
    fmt("$v = bitcast<$t>(atomicExchange(&b$u[at_$o($v)], bitcast<$s>($v)));\n}\n", v, value,
        jitc_webgpu_binding(ptr), ptr, index, jitc_webgpu_atomic_type(ptr), value);
}

void jitc_webgpu_render_scatter_cas(Variable *v) {
    const Variable *ptr     = jitc_var(v->dep[0]),
                   *compare = jitc_var(v->dep[1]),
                   *value   = jitc_var(v->dep[2]),
                   *index   = jitc_var(v->dep[3]),
                   *mask    = jitc_var(((ScatterCASDData *) v->data)->mask);
    const char *type = jitc_webgpu_atomic_type(ptr);
    v->consumed = 1;

    fmt("var $v_out_0: $t;\n"
        "var $v_out_1: bool;\n",
        v, value, v);
    jitc_webgpu_render_guard(ptr, index, mask);
    // The weak exchange may fail even though the values match. Try again then.
    fmt("let expected = bitcast<$s>($v);\n"
        "loop {\n"
        "let result = atomicCompareExchangeWeak(&b$u[at_$o($v)], expected, bitcast<$s>($v));\n"
        "$v_out_0 = bitcast<$t>(result.old_value);\n"
        "$v_out_1 = result.exchanged;\n"
        "if (result.exchanged || result.old_value != expected) { break; }\n"
        "}\n"
        "}\n",
        type, compare, jitc_webgpu_binding(ptr), ptr, index, type, value, v, value, v);
}

void jitc_webgpu_render_bounds_check(const Variable *v) {
    const Variable *index = jitc_var(v->dep[0]),
                   *mask  = jitc_var(v->dep[1]),
                   *ptr   = jitc_var(v->dep[2]);

    // The core reports one of the offending indices
    fmt("let $v = $v && $v < $uu;\n"
        "if ($v && !$v) { store_$o(0u, $v); }\n",
        v, mask, index, (uint32_t) v->literal, mask, v, ptr, index);
}
