/*
    src/webgpu_eval.cpp -- This file contains the logic that assembles a WGSL
    representation from a recorded Dr.Jit computation graph.

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.

 * Its format interface supports the following format string characters.
 *
 *  Format  Input          Example result    Description
 * --------------------------------------------------------------------------
 *  $u      uint32_t      `1234`             Decimal number (32 bit)
 * --------------------------------------------------------------------------
 *  $s      const char *  `foo`              Zero-terminated string
 * --------------------------------------------------------------------------
 *  $t      Variable      `f32`              Variable type
 * --------------------------------------------------------------------------
 *  $v      Variable      `r1234`            Variable name
 * --------------------------------------------------------------------------
 *  $o      Variable      `2`                Index of a kernel parameter
 * --------------------------------------------------------------------------
 *
 * Shaders cannot use pointers. They access arrays through functions that are
 * specific to a parameter, e.g. for the parameter 2:
 *
 *   size_2()       number of entries
 *   load_2(i)      read an entry
 *   store_2(i, x)  write an entry
 *   at_2(i)        position in the binding, for atomic operations
 *
 * These hide how arrays are stored. All bindings consist of 32 bit words. A
 * mask uses one word per entry, and a 64 bit integer uses two of them. Kernels
 * with many parameters furthermore share bindings, see \ref WebGPULayout.
 *
 * Sizes and positions are launch parameters. A kernel can therefore be reused
 * for arrays of any size.
 */

#include "webgpu_eval.h"
#include "cond.h"
#include "log.h"
#include "loop.h"
#include "op.h"
#include "webgpu_core.h"
#include "webgpu_wgsl.h"

/// Position of the kernel's parameters
static std::vector<uint32_t> webgpu_bindings;

uint32_t jitc_webgpu_binding(const Variable *ptr) {
    return webgpu_bindings[ptr->param_offset / sizeof(void *)];
}

void jitc_webgpu_check(const Variable &v) {
    VarType vt = (VarType) v.type;
    if (jitc_webgpu_supports(vt))
        return;

    // Pointers must refer to a variable, whose array the kernel can then bind
    if (vt == VarType::Pointer && v.is_literal() && v.dep[3])
        return;

    if (vt == VarType::Void) {
        switch ((VarKind) v.kind) {
            case VarKind::Nop:
            case VarKind::Scatter:
            case VarKind::ScatterCAS:
            case VarKind::LoopStart:
            case VarKind::LoopCond:
            case VarKind::LoopEnd:
            case VarKind::CondStart:
            case VarKind::CondMid:
            case VarKind::CondEnd:
                return;
            default:
                break;
        }
    }

    // The caller has handed over the references that 'v' holds, or its data
    if (v.is_evaluated()) {
        if (!v.retain_data)
            jitc_free(v.data);
    } else {
        for (uint32_t index : v.dep)
            jitc_var_dec_ref(index);
    }

    jitc_raise("The WebGPU backend does not support variables of type '%s' (operation '%s')",
               type_name[(int) vt], var_kind_name[v.kind]);
}

// ----------------------------------------------------------------------------
// Kernel parameters
// ----------------------------------------------------------------------------

WebGPULayout::WebGPULayout(size_t params)
    : shared(params > jitc_webgpu_device().limits.maxStorageBuffersPerShaderStage) { }

void WebGPULayout::add(WebGPUAccess access, uint64_t words) {
    const WGPULimits &limits = jitc_webgpu_device().limits;
    uint64_t max_words = limits.maxStorageBufferBindingSize / 4;

    // Bindings fill up in order, hence only the last one of a kind has space
    size_t i = bindings.size();
    if (shared) {
        for (size_t j = 0; j < bindings.size(); ++j)
            if (bindings[j].access == access && bindings[j].words + words <= max_words)
                i = j;
    }

    if (i == bindings.size()) {
        if (words > max_words || i == limits.maxStorageBuffersPerShaderStage)
            jitc_raise("jit_webgpu_layout(): the arrays of this kernel do not fit into the "
                       "storage bindings of the device. Evaluate intermediate results using "
                       "jit_eval() to split it.");
        bindings.push_back({ access, 0 });
    }

    slots.push_back({ (uint32_t) i, (uint32_t) bindings[i].words });
    bindings[i].words += words;
}

/// Emit an expression for a word of the uniform buffer
static void jitc_webgpu_render_uniform(uint32_t index) {
    const char *component[] = { "x", "y", "z", "w" };
    fmt("params[$u].$s", index / 4, component[index % 4]);
}

/// Declare the functions that access a parameter
static void jitc_webgpu_render_accessors(const Variable *v, const WebGPULayout &layout) {
    uint32_t slot = v->param_offset / (uint32_t) sizeof(void *), binding = webgpu_bindings[slot];
    WebGPUAccess access = layout.bindings[binding].access;
    const Variable *a = (VarType) v->type == VarType::Pointer ? jitc_var(v->dep[3]) : v;
    bool mask = (VarType) a->type == VarType::Bool, wide = type_size[a->type] == 8;

    fmt("fn size_$u() -> u32 { return ", slot);
    jitc_webgpu_render_uniform(2 + 2 * slot);
    fmt("; }\nfn at_$u(i: u32) -> u32 { return ", slot);
    if (layout.shared) {
        jitc_webgpu_render_uniform(1 + 2 * slot);
        put(" + ");
    }
    if (wide)
        put("2u * ");
    put("i; }\n");

    if (access == WebGPUAccess::Read) {
        fmt("fn load_$u(i: u32) -> $t { ", slot, a);
        if (wide)
            fmt("let j = at_$u(i); return vec2u(b$u[j], b$u[j + 1u]);", slot, binding, binding);
        else if (mask)
            fmt("return b$u[at_$u(i)] != 0u;", binding, slot);
        else
            fmt("return bitcast<$t>(b$u[at_$u(i)]);", a, binding, slot);
    } else {
        fmt("fn store_$u(i: u32, x: $t) { ", slot, a);
        if (access == WebGPUAccess::AtomicInt)
            fmt("atomicStore(&b$u[at_$u(i)], bitcast<i32>(x));", binding, slot);
        else if (access == WebGPUAccess::AtomicUInt)
            fmt("atomicStore(&b$u[at_$u(i)], bitcast<u32>(x));", binding, slot);
        else if (wide)
            fmt("let j = at_$u(i); b$u[j] = x.x; b$u[j + 1u] = x.y;", slot, binding, binding);
        else if (mask)
            fmt("b$u[at_$u(i)] = u32(x);", binding, slot);
        else
            fmt("b$u[at_$u(i)] = bitcast<u32>(x);", binding, slot);
    }
    put(" }\n");
}

/// Declare all parameters
static void jitc_webgpu_render_params(ScheduledGroup group) {
    for (KernelParamInfo &info : kernel_param_info)
        info.kind = (uint8_t) (info.write ? WebGPUAccess::Write : WebGPUAccess::Read);

    for (uint32_t i = group.start; i != group.end; ++i) {
        const Variable *v = jitc_var(schedule[i].index);
        if (!jitc_webgpu_is_atomic(v))
            continue;
        const Variable *ptr = jitc_var(v->dep[(VarKind) v->kind == VarKind::BoundsCheck ? 2 : 0]);
        bool is_int = (VarType) jitc_var(ptr->dep[3])->type == VarType::Int32;
        kernel_param_info[ptr->param_offset / sizeof(void *)].kind =
            (uint8_t) (is_int ? WebGPUAccess::AtomicInt : WebGPUAccess::AtomicUInt);
    }

    WebGPULayout layout(kernel_param_info.size());
    webgpu_bindings.clear();
    for (uint32_t i = group.start; i != group.end; ++i) {
        const Variable *v = jitc_var(schedule[i].index);
        ParamType pt = (ParamType) v->param_type;
        if (pt == ParamType::Register)
            continue;

        const Variable *a = (VarType) v->type == VarType::Pointer ? jitc_var(v->dep[3]) : v;
        uint64_t words = (uint64_t) (pt == ParamType::Output ? group.size : a->size) *
                         (a->is_array() ? a->array_length : 1) *
                         (type_size[a->type] == 8 ? 2 : 1);
        layout.add((WebGPUAccess) kernel_param_info[webgpu_bindings.size()].kind, words);
        webgpu_bindings.push_back(layout.slots.back().binding);
        jitc_webgpu_render_accessors(v, layout);
    }

    for (uint32_t i = 0; i < layout.bindings.size(); ++i) {
        WebGPUAccess access = layout.bindings[i].access;
        fmt("@group(0) @binding($u) var<storage, $s> b$u: array<$s>;\n", i,
            access == WebGPUAccess::Read ? "read" : "read_write", i,
            access == WebGPUAccess::AtomicUInt  ? "atomic<u32>"
            : access == WebGPUAccess::AtomicInt ? "atomic<i32>"
                                                : "u32");
    }
    fmt("@group(0) @binding($u) var<uniform> params: array<vec4u, $u>;\n\n",
        (uint32_t) layout.bindings.size(), (uint32_t) webgpu_bindings.size() / 2 + 1);
}

// ----------------------------------------------------------------------------
// Control flow
// ----------------------------------------------------------------------------

/// Emit code at the start and end of a loop. Each iteration takes a snapshot
/// of the state, so that the assignments at the end can be sequential.
static void jitc_webgpu_render_loop_state(const LoopData *ld, bool start) {
    for (size_t i = 0; i < ld->size; ++i) {
        const Variable *inner_in = jitc_var(ld->inner_in[i]);
        if (!inner_in->reg_index || inner_in->is_array() || ld->inner_in[i] == ld->outer_in[i])
            continue;
        const Variable *value = jitc_var(start ? ld->outer_in[i] : ld->inner_out[i]);
        if (start && value->reg_index)
            fmt("var $v_state = $v;\n", inner_in, value);
        else if (start)
            fmt("var $v_state: $t;\n", inner_in, inner_in);
        else if (value->reg_index && value != inner_in)
            fmt("$v_state = $v;\n", inner_in, value);
    }
}

/// Assign the results of one side of a conditional
static void jitc_webgpu_render_cond_state(const CondData *cd, const std::vector<uint32_t> &values) {
    for (size_t i = 0; i < cd->indices_out.size(); ++i) {
        const Variable *out = jitc_var(cd->indices_out[i]), *value = jitc_var(values[i]);
        if (jitc_cond_output_active(out) && value->reg_index)
            fmt("$v = $v;\n", out, value);
    }
}

// ----------------------------------------------------------------------------
// Operations
// ----------------------------------------------------------------------------

static void jitc_webgpu_render_binary(const Variable *v, const char *op) {
    fmt("let $v = $v $s $v;\n", v, jitc_var(v->dep[0]), op, jitc_var(v->dep[1]));
}

static void jitc_webgpu_render_call(const Variable *v, const char *fn) {
    fmt("let $v = $s($v);\n", v, fn, jitc_var(v->dep[0]));
}

/// Emit a rounding operation that is optionally fused with a conversion
static void jitc_webgpu_render_round(const Variable *v, const char *fn) {
    fmt("let $v = $t($s($v));\n", v, v, fn, jitc_var(v->dep[0]));
}

static void jitc_webgpu_render_minmax(const Variable *v, const char *fn, const char *nan_fn) {
    const Variable *a0 = jitc_var(v->dep[0]), *a1 = jitc_var(v->dep[1]);
    if (jitc_is_float(v)) {
        jitc_register_global(webgpu_wgsl_nan);
        fmt("let $v = $s($s($v, $v), $v, $v);\n", v, nan_fn, fn, a0, a1, a0, a1);
    } else {
        fmt("let $v = $s($v, $v);\n", v, fn, a0, a1);
    }
}

/// Emit a bitwise operation. The second operand can be a mask.
static void jitc_webgpu_render_bitwise(const Variable *v, const char *op) {
    const Variable *a0 = jitc_var(v->dep[0]), *a1 = jitc_var(v->dep[1]);
    if (a0->type != a1->type)
        fmt("let $v = bitcast<$t>(bitcast<u32>($v) $s select(0u, 0xffffffffu, $v));\n", v, v, a0,
            op, a1);
    else if (jitc_is_float(v))
        fmt("let $v = bitcast<$t>(bitcast<u32>($v) $s bitcast<u32>($v));\n", v, v, a0, op, a1);
    else
        fmt("let $v = $v $s $v;\n", v, a0, op, a1);
}

static void jitc_webgpu_render_literal(const Variable *v) {
    uint32_t bits = (uint32_t) v->literal;
    switch ((VarType) v->type) {
        case VarType::Bool:
            fmt("let $v = $s;\n", v, bits ? "true" : "false");
            break;

        case VarType::Float32:
            jitc_register_global(webgpu_wgsl_literal);
            fmt("let $v = drjit_f32($uu);\n", v, bits);
            break;

        case VarType::Int64:
        case VarType::UInt64:
            fmt("let $v = vec2u($uu, $uu);\n", v, bits, (uint32_t) (v->literal >> 32));
            break;

        default:
            fmt("let $v = bitcast<$t>($uu);\n", v, v, bits);
            break;
    }
}

static void jitc_webgpu_render(Variable *v) {
    if (v->is_array() || (VarKind) v->kind == VarKind::ArrayRead) {
        jitc_webgpu_render_array(v);
        return;
    }

    switch ((VarKind) v->kind) {
        // -- Memory --
        case VarKind::Gather:      jitc_webgpu_render_gather(v); return;
        case VarKind::ScatterInc:  jitc_webgpu_render_scatter_inc(v); return;
        case VarKind::ScatterExch: jitc_webgpu_render_scatter_exch(v); return;
        case VarKind::ScatterCAS:  jitc_webgpu_render_scatter_cas(v); return;
        case VarKind::BoundsCheck: jitc_webgpu_render_bounds_check(v); return;
        case VarKind::Scatter: {
            uint32_t slot = jitc_var(v->dep[0])->param_offset / (uint32_t) sizeof(void *);
            jitc_webgpu_render_scatter(
                v, (WebGPUAccess) kernel_param_info[slot].kind != WebGPUAccess::Write);
            return;
        }

        // Extract an output of a compare-and-swap operation
        case VarKind::Extract:
            fmt("let $v = $v_out_$u;\n", v, jitc_var(v->dep[0]), (uint32_t) v->literal);
            return;

        // -- Loops --
        case VarKind::LoopStart:
            jitc_webgpu_render_loop_state((LoopData *) v->data, /*start=*/true);
            put("loop {\n");
            return;

        case VarKind::LoopCond:
            fmt("if (!$v) { break; }\n", jitc_var(v->dep[1]));
            return;

        case VarKind::LoopEnd:
            jitc_webgpu_render_loop_state((LoopData *) jitc_var(v->dep[0])->data, /*start=*/false);
            put("}\n");
            return;

        case VarKind::LoopPhi:
            fmt("let $v = $v_state;\n", v, v);
            return;

        case VarKind::LoopOutput: {
            const LoopData *ld = (LoopData *) jitc_var(v->dep[0])->data;
            fmt("let $v = $v_state;\n", v, jitc_var(ld->inner_in[v->literal]));
            return;
        }

        // -- Conditionals --
        case VarKind::CondStart: {
            const CondData *cd = (CondData *) v->data;
            for (const WeakRef &ref : cd->indices_out) {
                const Variable *out = jitc_var(ref);
                if (jitc_cond_output_active(out))
                    fmt("var $v: $t;\n", out, out);
            }
            fmt("if ($v) {\n", jitc_var(v->dep[0]));
            return;
        }

        case VarKind::CondMid: {
            const CondData *cd = (CondData *) jitc_var(v->dep[0])->data;
            jitc_webgpu_render_cond_state(cd, cd->indices_t);
            put("} else {\n");
            return;
        }

        case VarKind::CondEnd: {
            const CondData *cd = (CondData *) jitc_var(v->dep[0])->data;
            jitc_webgpu_render_cond_state(cd, cd->indices_f);
            put("}\n");
            return;
        }

        case VarKind::CondOutput:
        case VarKind::Nop:
            return;

        // Input of a function that was inlined
        case VarKind::CallInput:
            fmt("let $v = $v;\n", v, jitc_var(v->dep[0]));
            return;

        case VarKind::Undefined:
            fmt("let $v = $t();\n", v, v);
            return;

        case VarKind::Literal:
            jitc_webgpu_render_literal(v);
            return;

        default:
            break;
    }

    if (jitc_webgpu_is_int64(v)) {
        jitc_webgpu_render_int64(v);
        return;
    }

    const Variable *a0 = v->dep[0] ? jitc_var(v->dep[0]) : nullptr,
                   *a1 = v->dep[1] ? jitc_var(v->dep[1]) : nullptr,
                   *a2 = v->dep[2] ? jitc_var(v->dep[2]) : nullptr;
    VarType vt = (VarType) v->type;

    switch ((VarKind) v->kind) {
        case VarKind::Counter:     fmt("let $v = $t(i);\n", v, v); break;
        // The kernel skips threads beyond its size
        case VarKind::DefaultMask: fmt("let $v = true;\n", v); break;

        // -- Arithmetic --
        case VarKind::Add: jitc_webgpu_render_binary(v, "+"); break;
        case VarKind::Sub: jitc_webgpu_render_binary(v, "-"); break;
        case VarKind::Mul: jitc_webgpu_render_binary(v, "*"); break;

        case VarKind::Div:
        case VarKind::DivApprox:
        case VarKind::Mod: {
            const char *op = (VarKind) v->kind == VarKind::Mod ? "%" : "/";
            if (jitc_is_float(v))
                jitc_webgpu_render_binary(v, op);
            else // Match other backends, where a division by zero sets all bits
                fmt("let $v = select($v $s $v, bitcast<$t>(0xffffffffu), $v == 0);\n", v, a0, op,
                    a1, v, a1);
            break;
        }

        case VarKind::MulHi:
            jitc_register_global(webgpu_wgsl_int64);
            fmt("let $v = $s($v, $v);\n", v, jitc_is_sint(v) ? "drjit_mul_hi_i32" : "drjit_mul_hi",
                a0, a1);
            break;

        case VarKind::Fma:
            if (jitc_is_float(v))
                fmt("let $v = fma($v, $v, $v);\n", v, a0, a1, a2);
            else
                fmt("let $v = $v * $v + $v;\n", v, a0, a1, a2);
            break;

        case VarKind::Neg:
            if (vt == VarType::UInt32)
                fmt("let $v = 0u - $v;\n", v, a0);
            else
                fmt("let $v = -$v;\n", v, a0);
            break;

        case VarKind::Min:  jitc_webgpu_render_minmax(v, "min", "drjit_keep_nan"); break;
        case VarKind::Max:  jitc_webgpu_render_minmax(v, "max", "drjit_keep_nan"); break;
        case VarKind::FMin: jitc_webgpu_render_minmax(v, "min", "drjit_skip_nan"); break;
        case VarKind::FMax: jitc_webgpu_render_minmax(v, "max", "drjit_skip_nan"); break;

        case VarKind::Copysign:
            fmt("let $v = bitcast<f32>((bitcast<u32>($v) & 0x7fffffffu) | "
                "(bitcast<u32>($v) & 0x80000000u));\n", v, a0, a1);
            break;

        case VarKind::Rcp:
        case VarKind::RcpApprox:   fmt("let $v = 1.0f / $v;\n", v, a0); break;
        case VarKind::Abs:         jitc_webgpu_render_call(v, "abs"); break;
        case VarKind::Sqrt:
        case VarKind::SqrtApprox:  jitc_webgpu_render_call(v, "sqrt"); break;
        case VarKind::RSqrtApprox: jitc_webgpu_render_call(v, "inverseSqrt"); break;
        case VarKind::Sin:         jitc_webgpu_render_call(v, "sin"); break;
        case VarKind::Cos:         jitc_webgpu_render_call(v, "cos"); break;
        case VarKind::Exp2:        jitc_webgpu_render_call(v, "exp2"); break;
        case VarKind::Log2:        jitc_webgpu_render_call(v, "log2"); break;
        case VarKind::Tanh:        jitc_webgpu_render_call(v, "tanh"); break;

        case VarKind::Ceil:  jitc_webgpu_render_round(v, "ceil"); break;
        case VarKind::Floor: jitc_webgpu_render_round(v, "floor"); break;
        case VarKind::Round: jitc_webgpu_render_round(v, "round"); break;
        case VarKind::Trunc: jitc_webgpu_render_round(v, "trunc"); break;

        // -- Comparisons --
        case VarKind::Eq:  jitc_webgpu_render_binary(v, "=="); break;
        case VarKind::Neq: jitc_webgpu_render_binary(v, "!="); break;
        case VarKind::Lt:  jitc_webgpu_render_binary(v, "<"); break;
        case VarKind::Le:  jitc_webgpu_render_binary(v, "<="); break;
        case VarKind::Gt:  jitc_webgpu_render_binary(v, ">"); break;
        case VarKind::Ge:  jitc_webgpu_render_binary(v, ">="); break;

        case VarKind::Select:
            fmt("let $v = select($v, $v, $v);\n", v, a2, a1, a0);
            break;

        // -- Bit operations --
        case VarKind::Popc: jitc_webgpu_render_call(v, "countOneBits"); break;
        case VarKind::Clz:  jitc_webgpu_render_call(v, "countLeadingZeros"); break;
        case VarKind::Ctz:  jitc_webgpu_render_call(v, "countTrailingZeros"); break;
        case VarKind::Brev: jitc_webgpu_render_call(v, "reverseBits"); break;
        case VarKind::And:  jitc_webgpu_render_bitwise(v, "&"); break;
        case VarKind::Or:   jitc_webgpu_render_bitwise(v, "|"); break;
        case VarKind::Xor:  jitc_webgpu_render_bitwise(v, vt == VarType::Bool ? "!=" : "^"); break;
        case VarKind::Shl:  fmt("let $v = $v << u32($v);\n", v, a0, a1); break;
        case VarKind::Shr:  fmt("let $v = $v >> u32($v);\n", v, a0, a1); break;

        case VarKind::Not:
            if (vt == VarType::Bool)
                fmt("let $v = !$v;\n", v, a0);
            else
                fmt("let $v = bitcast<$t>(~bitcast<u32>($v));\n", v, v, a0);
            break;

        // -- Conversions --
        case VarKind::Cast:
            fmt("let $v = $t($v);\n", v, v, a0);
            break;

        case VarKind::Bitcast:
            if (vt == VarType::Bool)
                fmt("let $v = $v;\n", v, a0);
            else
                fmt("let $v = bitcast<$t>($v);\n", v, v, a0);
            break;

        default:
            jitc_raise("The WebGPU backend does not support the operation '%s'",
                       var_kind_name[v->kind]);
    }
}

// ----------------------------------------------------------------------------
// Entry point
// ----------------------------------------------------------------------------

void jitc_webgpu_assemble(ScheduledGroup group) {
    jitc_webgpu_render_params(group);

    // An index beyond the last full workgroup can wrap around
    fmt("@compute @workgroup_size($u)\n"
        "fn drjit_^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^(@builtin(workgroup_id) id: vec3u,\n"
        "    @builtin(num_workgroups) grid: vec3u, @builtin(local_invocation_index) lane: u32) {\n"
        "let size = params[0].x;\n"
        "let group = id.y * grid.x + id.x;\n"
        "let i = group * $uu + lane;\n"
        "if (i >= size || i / $uu != group) { return; }\n",
        WebGPUGroupSize, WebGPUGroupSize, WebGPUGroupSize);

    // Several branches can refer to the same literal, hence declare them first
    for (uint32_t gi = group.start; gi != group.end; ++gi) {
        const Variable *v = jitc_var(schedule[gi].index);
        if (v->is_literal() && (VarType) v->type != VarType::Pointer)
            jitc_webgpu_render_literal(v);
    }

    for (uint32_t gi = group.start; gi != group.end; ++gi) {
        Variable *v = jitc_var(schedule[gi].index);
        ParamType pt = (ParamType) v->param_type;

        // All threads would repeat an atomic operation that should run once
        if (v->size != group.size && !v->symbolic && jitc_webgpu_is_atomic(v))
            jitc_raise("The WebGPU backend cannot broadcast the result of the operation '%s'. "
                       "Evaluate it first using jit_eval().", var_kind_name[v->kind]);

        if (pt == ParamType::Input) {
            if ((VarType) v->type == VarType::Pointer)
                continue;
            if (v->is_array())
                jitc_webgpu_render_array_load(v);
            else
                fmt("let $v = load_$o($s);\n", v, v, v->size == 1 ? "0u" : "i");
            continue;
        }

        if (!v->is_literal())
            jitc_webgpu_render(v);

        if (pt == ParamType::Output) {
            if (v->is_array())
                jitc_webgpu_render_array_store(v);
            else
                fmt("store_$o(i, $v);\n", v, v);
        }
    }
    put("}\n");

    // Declarations can follow their use
    for (auto &it : globals_map)
        put(globals.get() + it.second.start, it.second.length);
}
