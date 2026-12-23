/*
    src/webgpu_int64.cpp -- WebGPU code generation for 64 bit integers

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#include "webgpu_eval.h"
#include "log.h"
#include "webgpu_wgsl.h"

static bool is_int64(uint32_t vt) {
    return (VarType) vt == VarType::Int64 || (VarType) vt == VarType::UInt64;
}

/// The operands determine the type of comparisons and conversions
static const Variable *jitc_webgpu_operand(const Variable *v) {
    return jitc_var(v->dep[(VarKind) v->kind == VarKind::Select ? 1 : 0]);
}

bool jitc_webgpu_is_int64(const Variable *v) {
    return is_int64(v->type) || (v->dep[0] && is_int64(jitc_webgpu_operand(v)->type));
}

/// Emit a conversion from or to a 64 bit integer
static void jitc_webgpu_render_cast64(const Variable *v, const Variable *a) {
    const char *is_signed = jitc_is_sint(is_int64(v->type) ? v : a) ? "true" : "false";
    if (is_int64(v->type)) {
        if (is_int64(a->type))
            fmt("let $v = $v;\n", v, a);
        else if ((VarType) a->type == VarType::Int32)
            fmt("let $v = vec2u(u32($v), u32($v >> 31u));\n", v, a, a);
        else if ((VarType) a->type == VarType::Float32)
            fmt("let $v = drjit_int64_from_f32($v, $s);\n", v, a, is_signed);
        else
            fmt("let $v = vec2u(u32($v), 0u);\n", v, a);
    } else if ((VarType) v->type == VarType::Float32) {
        jitc_register_global(webgpu_wgsl_div64);
        fmt("let $v = drjit_f32_from64($v, $s);\n", v, a, is_signed);
    } else if ((VarType) v->type == VarType::Bool) {
        fmt("let $v = any($v != vec2u());\n", v, a);
    } else {
        fmt("let $v = $t($v.x);\n", v, v, a);
    }
}

void jitc_webgpu_render_int64(const Variable *v) {
    const Variable *a0 = jitc_var(v->dep[0]),
                   *a1 = v->dep[1] ? jitc_var(v->dep[1]) : nullptr,
                   *a2 = v->dep[2] ? jitc_var(v->dep[2]) : nullptr;
    const char *is_signed = jitc_is_sint(jitc_webgpu_operand(v)) ? "true" : "false";
    jitc_register_global(webgpu_wgsl_int64);

    auto call = [&](const char *fn) { fmt("let $v = $s($v, $v);\n", v, fn, a0, a1); };
    auto less = [&](const char *negate, const Variable *a, const Variable *b) {
        fmt("let $v = $sdrjit_lt64($v, $v, $s);\n", v, negate, a, b, is_signed);
    };
    auto bitwise = [&](const char *op) {
        if ((VarType) a1->type == VarType::Bool)
            fmt("let $v = $v $s vec2u(select(0u, 0xffffffffu, $v));\n", v, a0, op, a1);
        else
            fmt("let $v = $v $s $v;\n", v, a0, op, a1);
    };

    switch ((VarKind) v->kind) {
        case VarKind::Counter: fmt("let $v = vec2u(i, 0u);\n", v); break;
        case VarKind::Add: call("drjit_add64"); break;
        case VarKind::Sub: call("drjit_sub64"); break;
        case VarKind::Mul: call("drjit_mul64"); break;
        case VarKind::Neg: fmt("let $v = drjit_sub64(vec2u(), $v);\n", v, a0); break;
        case VarKind::Not: fmt("let $v = ~$v;\n", v, a0); break;
        case VarKind::Clz: fmt("let $v = vec2u(drjit_clz64($v), 0u);\n", v, a0); break;
        case VarKind::Ctz: fmt("let $v = vec2u(drjit_ctz64($v), 0u);\n", v, a0); break;
        case VarKind::Popc: fmt("let $v = vec2u(dot(countOneBits($v), vec2u(1u)), 0u);\n", v, a0); break;
        case VarKind::Brev: fmt("let $v = reverseBits($v.yx);\n", v, a0); break;
        case VarKind::Abs: fmt("let $v = drjit_neg64_if($v, $v.y >= 0x80000000u);\n", v, a0, a0); break;

        case VarKind::Fma:
            fmt("let $v = drjit_add64(drjit_mul64($v, $v), $v);\n", v, a0, a1, a2);
            break;

        case VarKind::MulHi:
            fmt("let $v = drjit_mul_hi64($v, $v, $s);\n", v, a0, a1, is_signed);
            break;

        case VarKind::MulWide:
            if ((VarType) a0->type == VarType::UInt32)
                call("drjit_mul_wide");
            else
                fmt("let $v = drjit_mul64(vec2u(u32($v), u32($v >> 31u)), "
                    "vec2u(u32($v), u32($v >> 31u)));\n", v, a0, a0, a1, a1);
            break;

        case VarKind::Div:
        case VarKind::Mod:
            jitc_register_global(webgpu_wgsl_div64);
            fmt("let $v = drjit_divmod64($v, $v, $s, $s);\n", v, a0, a1, is_signed,
                (VarKind) v->kind == VarKind::Mod ? "true" : "false");
            break;

        case VarKind::And: bitwise("&"); break;
        case VarKind::Or:  bitwise("|"); break;
        case VarKind::Xor: bitwise("^"); break;
        case VarKind::Shl: fmt("let $v = drjit_shl64($v, $v.x);\n", v, a0, a1); break;
        case VarKind::Shr:
            fmt("let $v = drjit_shr64($v, $v.x, $s);\n", v, a0, a1, is_signed);
            break;

        case VarKind::Eq:  fmt("let $v = all($v == $v);\n", v, a0, a1); break;
        case VarKind::Neq: fmt("let $v = any($v != $v);\n", v, a0, a1); break;
        case VarKind::Lt:  less("", a0, a1); break;
        case VarKind::Gt:  less("", a1, a0); break;
        case VarKind::Le:  less("!", a1, a0); break;
        case VarKind::Ge:  less("!", a0, a1); break;

        case VarKind::Min:
            fmt("let $v = select($v, $v, drjit_lt64($v, $v, $s));\n", v, a1, a0, a0, a1, is_signed);
            break;

        case VarKind::Max:
            fmt("let $v = select($v, $v, drjit_lt64($v, $v, $s));\n", v, a0, a1, a0, a1, is_signed);
            break;

        case VarKind::Select:
            fmt("let $v = select($v, $v, $v);\n", v, a2, a1, a0);
            break;

        case VarKind::Cast:
        case VarKind::Bitcast:
            jitc_webgpu_render_cast64(v, a0);
            break;

        default:
            jitc_raise("The WebGPU backend does not support the 64 bit integer operation '%s'",
                       var_kind_name[v->kind]);
    }
}
