/*
    src/webgpu_wgsl.h -- Arithmetic that WGSL lacks

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#pragma once

/// Single precision addition on the bits of the operands. There are no atomic
/// floating point operations in WGSL, and its regular addition may flush
/// subnormals and need not handle infinities and NaNs.
constexpr const char *webgpu_wgsl_fadd = R"(
fn drjit_fadd(x: u32, y: u32) -> u32 {
    // Order by magnitude. The larger operand supplies the sign except for zero.
    let swap = (x & 0x7fffffffu) < (y & 0x7fffffffu);
    let a = select(x, y, swap);
    let b = select(y, x, swap);
    let am = a & 0x7fffffffu;
    let bm = b & 0x7fffffffu;
    let sign = a & 0x80000000u;
    let subtract = ((a ^ b) & 0x80000000u) != 0u;
    if (am >= 0x7f800000u) {
        if (am > 0x7f800000u || (bm == 0x7f800000u && subtract)) {
            return 0x7fc00000u;
        }
        return a;
    }
    if (am == 0u) { return a & b; }
    if (bm == 0u) { return a; }
    if (subtract && am == bm) { return 0u; }

    // Subnormals share the smallest normal exponent without its leading one.
    var e = max(am >> 23u, 1u);
    let gap = e - max(bm >> 23u, 1u);
    if (gap > 27u) { return a; }
    let hi = ((am & 0x7fffffu) | select(0u, 0x800000u, am >= 0x800000u)) << 3u;
    let lo = ((bm & 0x7fffffu) | select(0u, 0x800000u, bm >= 0x800000u)) << 3u;

    // Keep guard, round and sticky bits across alignment and normalization.
    let sticky = select(0u, 1u, (lo & ((1u << gap) - 1u)) != 0u);
    let aligned = (lo >> gap) | sticky;
    var sum = select(hi + aligned, hi - aligned, subtract);
    if (sum >= (1u << 27u)) {
        sum = (sum >> 1u) | (sum & 1u);
        e += 1u;
    } else if (sum < (1u << 26u)) {
        let shift = min(countLeadingZeros(sum) - 5u, e - 1u);
        sum <<= shift;
        e -= shift;
    }
    if (e >= 255u) { return sign | 0x7f800000u; }

    // Round to nearest, ties to even. The hidden bit and any carry are
    // absorbed into the exponent field, including overflow to infinity.
    let rounded = (sum + 3u + ((sum >> 3u) & 1u)) >> 3u;
    return sign | (((e - 1u) << 23u) + rounded);
}
)";

/// Minimum and maximum on the bits of the operands, which preserves subnormals
/// and the order of signed zeros. A NaN only results if both operands are NaNs.
constexpr const char *webgpu_wgsl_fminmax = R"(
fn drjit_order(x: u32) -> u32 {
    // Map numbers and NaNs to integers that compare in the same way
    return x ^ select(0x80000000u, 0xffffffffu, x >= 0x80000000u);
}
fn drjit_nan_bits(x: u32) -> bool { return (x & 0x7fffffffu) > 0x7f800000u; }
fn drjit_fmin(a: u32, b: u32) -> u32 {
    let less = drjit_order(a) < drjit_order(b);
    return select(b, a, drjit_nan_bits(b) || (!drjit_nan_bits(a) && less));
}
fn drjit_fmax(a: u32, b: u32) -> u32 {
    let greater = drjit_order(a) > drjit_order(b);
    return select(b, a, drjit_nan_bits(b) || (!drjit_nan_bits(a) && greater));
}
)";

/// Turn bits into a number. Constant expressions of WGSL must not yield
/// infinities or NaNs, but function calls are not constant expressions.
constexpr const char *webgpu_wgsl_literal = R"(
fn drjit_f32(bits: u32) -> f32 { return bitcast<f32>(bits); }
)";

/// The minimum and maximum of WGSL may return either operand if one is a NaN.
/// Given such a result, propagate or ignore NaNs.
constexpr const char *webgpu_wgsl_nan = R"(
fn drjit_is_nan(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u;
}
fn drjit_keep_nan(result: f32, a: f32, b: f32) -> f32 {
    return select(select(result, b, drjit_is_nan(b)), a, drjit_is_nan(a));
}
fn drjit_skip_nan(result: f32, a: f32, b: f32) -> f32 {
    return select(select(result, a, drjit_is_nan(b)), b, drjit_is_nan(a));
}
)";

/// 64 bit integers, stored as (low, high)
constexpr const char *webgpu_wgsl_int64 = R"(
// Carries are computed bitwise. Intel's Direct3D driver turns the comparison
// 'u32(lo < a.x)' into an instruction whose carry is sometimes wrong.
fn drjit_add64(a: vec2u, b: vec2u) -> vec2u {
    let lo = a.x + b.x;
    return vec2u(lo, a.y + b.y + (((a.x & b.x) | ((a.x | b.x) & ~lo)) >> 31u));
}
fn drjit_sub64(a: vec2u, b: vec2u) -> vec2u {
    let lo = a.x - b.x;
    return vec2u(lo, a.y - b.y - (((~a.x & b.x) | ((~a.x | b.x) & lo)) >> 31u));
}
fn drjit_mul_hi(a: u32, b: u32) -> u32 {
    let al = a & 0xffffu;
    let bl = b & 0xffffu;
    let ah = a >> 16u;
    let bh = b >> 16u;
    let t = ah * bl + ((al * bl) >> 16u);
    let u = al * bh + (t & 0xffffu);
    return ah * bh + (t >> 16u) + (u >> 16u);
}
fn drjit_mul_hi_i32(a: i32, b: i32) -> i32 {
    return i32(drjit_mul_hi(u32(a), u32(b))) - select(0, b, a < 0) - select(0, a, b < 0);
}
fn drjit_mul_wide(a: u32, b: u32) -> vec2u {
    return vec2u(a * b, drjit_mul_hi(a, b));
}
fn drjit_mul64(a: vec2u, b: vec2u) -> vec2u {
    return vec2u(a.x * b.x, drjit_mul_hi(a.x, b.x) + a.x * b.y + a.y * b.x);
}
fn drjit_mul_hi64(a: vec2u, b: vec2u, is_signed: bool) -> vec2u {
    let t = drjit_add64(drjit_mul_wide(a.y, b.x), vec2u(drjit_mul_hi(a.x, b.x), 0u));
    let u = drjit_add64(drjit_mul_wide(a.x, b.y), vec2u(t.x, 0u));
    var hi = drjit_add64(drjit_mul_wide(a.y, b.y), drjit_add64(vec2u(t.y, 0u), vec2u(u.y, 0u)));
    if (is_signed && a.y >= 0x80000000u) { hi = drjit_sub64(hi, b); }
    if (is_signed && b.y >= 0x80000000u) { hi = drjit_sub64(hi, a); }
    return hi;
}
fn drjit_shl64(a: vec2u, count: u32) -> vec2u {
    let n = count & 63u;
    if (n == 0u) { return a; }
    if (n >= 32u) { return vec2u(0u, a.x << (n - 32u)); }
    return vec2u(a.x << n, (a.y << n) | (a.x >> (32u - n)));
}
fn drjit_shr64(a: vec2u, count: u32, is_signed: bool) -> vec2u {
    let n = count & 63u;
    if (n == 0u) { return a; }
    let fill = select(0u, 0xffffffffu, is_signed && a.y >= 0x80000000u);
    let k = n & 31u;
    let hi = select(a.y >> k, u32(i32(a.y) >> k), is_signed);
    if (n >= 32u) { return vec2u(hi, fill); }
    return vec2u((a.x >> n) | (a.y << (32u - n)), hi);
}
fn drjit_lt64(a: vec2u, b: vec2u, is_signed: bool) -> bool {
    let flip = select(0u, 0x80000000u, is_signed);
    return (a.y ^ flip) < (b.y ^ flip) || (a.y == b.y && a.x < b.x);
}
fn drjit_clz64(a: vec2u) -> u32 {
    return select(countLeadingZeros(a.y), 32u + countLeadingZeros(a.x), a.y == 0u);
}
fn drjit_ctz64(a: vec2u) -> u32 {
    return select(countTrailingZeros(a.x), 32u + countTrailingZeros(a.y), a.x == 0u);
}
fn drjit_neg64_if(a: vec2u, negate: bool) -> vec2u {
    return select(a, drjit_sub64(vec2u(), a), negate);
}
fn drjit_int64_from_f32(x: f32, is_signed: bool) -> vec2u {
    // These steps are exact, since the scale is a power of two
    let magnitude = trunc(max(select(x, abs(x), is_signed), 0.0));
    let hi = floor(magnitude / 4294967296.0);
    return drjit_neg64_if(vec2u(u32(magnitude - hi * 4294967296.0), u32(hi)), is_signed && x < 0.0);
}
)";

/// Division of 64 bit integers, and conversion to floating point. Requires the
/// declarations above.
constexpr const char *webgpu_wgsl_div64 = R"(
fn drjit_divmod64(a: vec2u, b: vec2u, is_signed: bool, modulo: bool) -> vec2u {
    if (all(b == vec2u())) { return vec2u(0xffffffffu); }
    let neg_a = is_signed && a.y >= 0x80000000u;
    let neg_b = is_signed && b.y >= 0x80000000u;
    var r = drjit_neg64_if(a, neg_a);
    let divisor = drjit_neg64_if(b, neg_b);
    var q = vec2u();
    // Align the top bits first, so that no subtraction needs a 65th bit.
    for (var shift = i32(drjit_clz64(divisor)) - i32(drjit_clz64(r)); shift >= 0; shift--) {
        let trial = drjit_shl64(divisor, u32(shift));
        if (!drjit_lt64(r, trial, false)) {
            r = drjit_sub64(r, trial);
            q |= drjit_shl64(vec2u(1u, 0u), u32(shift));
        }
    }
    if (modulo) { return drjit_neg64_if(r, neg_a); }
    return drjit_neg64_if(q, neg_a != neg_b);
}
fn drjit_f32_from64(a: vec2u, is_signed: bool) -> f32 {
    if (all(a == vec2u())) { return 0.0f; }
    let negative = is_signed && a.y >= 0x80000000u;
    let value = drjit_neg64_if(a, negative);
    let zeros = drjit_clz64(value);
    let normalized = drjit_shl64(value, zeros);
    let mantissa = normalized.y >> 8u;
    let tail = normalized.y & 255u;
    let up = tail > 128u || (tail == 128u && (normalized.x != 0u || (mantissa & 1u) != 0u));
    // The implicit bit of the mantissa takes part in the sum, so that rounding
    // can carry into the exponent.
    let bits = ((189u - zeros) << 23u) + mantissa + u32(up);
    return bitcast<f32>(bits | select(0u, 0x80000000u, negative));
}
)";
