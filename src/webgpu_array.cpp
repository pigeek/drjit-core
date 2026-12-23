/*
    src/webgpu_array.cpp -- Functionality to create, read, and write
    variable arrays / WebGPU code generation component.

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#include "webgpu_eval.h"
#include "array.h"
#include "log.h"

static void jitc_webgpu_declare_array(const Variable *v) {
    fmt("var $v: array<$t, $u>;\n", v, v, (uint32_t) v->array_length);
}

/// Emit an access to an entry at a constant or variable offset
static void jitc_webgpu_render_array_access(const Variable *v, const Variable *array,
                                            const Variable *offset, const Variable *mask,
                                            const Variable *value) {
    uint32_t length = array->array_length;
    // The core stores the array as the offset of accesses with a constant one
    if (offset && offset->is_array())
        offset = nullptr;

    fmt("if ($v", mask);
    if (offset)
        fmt(" && $v < $uu", offset, length);
    put(") { ");
    if (!value)
        fmt("$v = ", v);
    if (offset)
        fmt("$v[$v]", array, offset);
    else
        fmt("$v[$u]", array, (uint32_t) v->literal);
    if (value)
        fmt(" = $v", value);
    put("; }\n");
}

void jitc_webgpu_render_array(Variable *v) {
    const Variable *a0 = v->dep[0] ? jitc_var(v->dep[0]) : nullptr,
                   *a1 = v->dep[1] ? jitc_var(v->dep[1]) : nullptr,
                   *a2 = v->dep[2] ? jitc_var(v->dep[2]) : nullptr,
                   *a3 = v->dep[3] ? jitc_var(v->dep[3]) : nullptr;

    switch ((VarKind) v->kind) {
        case VarKind::Array:
            if (a0 && a0->array_state != (uint32_t) ArrayState::Conflicted)
                v->reg_index = a0->reg_index;
            else
                jitc_webgpu_declare_array(v);
            break;

        case VarKind::ArrayInit:
            v->reg_index = a0->reg_index;
            fmt("for (var j = 0u; j < $uu; j++) { $v[j] = $v; }\n", (uint32_t) v->array_length, v,
                a1);
            break;

        case VarKind::ArrayPhi:
            v->reg_index = a0->reg_index;
            break;

        case VarKind::LoopPhi:
            v->reg_index = a3->reg_index;
            break;

        case VarKind::ArrayRead:
            fmt("var $v: $t;\n", v, v);
            jitc_webgpu_render_array_access(v, a0, a2, a1, nullptr);
            break;

        case VarKind::ArrayWrite:
            if (a0->array_state == (uint32_t) ArrayState::Conflicted) {
                // The original contents are still needed
                v->reg_index = jitc_array_buffer(v)->reg_index;
                fmt("$v = $v;\n", v, a0);
            } else {
                v->reg_index = a0->reg_index;
            }
            jitc_webgpu_render_array_access(v, v, a3, a2, a1);
            break;

        case VarKind::ArraySelect:
            v->reg_index = jitc_array_buffer(v)->reg_index;
            fmt("if ($v) { $v = $v; } else { $v = $v; }\n", a0, v, a1, v, a2);
            break;

        default:
            jitc_raise("The WebGPU backend does not support the array operation '%s'",
                       var_kind_name[v->kind]);
    }
}

// Evaluated arrays store the entries of all threads at offset 0, followed by
// those at offset 1, etc.

void jitc_webgpu_render_array_load(const Variable *v) {
    jitc_webgpu_declare_array(v);
    fmt("for (var j = 0u; j < $uu; j++) { $v[j] = load_$o($s); }\n", (uint32_t) v->array_length, v,
        v, v->size == 1 ? "j" : "j * size + i");
}

void jitc_webgpu_render_array_store(const Variable *v) {
    fmt("for (var j = 0u; j < $uu; j++) { store_$o(j * size + i, $v[j]); }\n",
        (uint32_t) v->array_length, v, v);
}
