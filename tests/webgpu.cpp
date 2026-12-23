/* Tests of features and limits that are specific to the WebGPU backend. The
   other files cover the operations that all backends have in common. */

#include "test.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

/// Kernels that Dr.Jit launched since the last query
static std::vector<KernelHistoryEntry> launches() {
    std::vector<KernelHistoryEntry> result;
    KernelHistoryEntry *history = jit_kernel_history();
    for (KernelHistoryEntry *e = history; e && e->backend != JitBackend::None; ++e) {
        result.push_back(*e);
        free(e->ir);
        result.back().ir = nullptr;
    }
    free(history);
    return result;
}

/// Set a flag for the duration of a scope
struct scoped_flag {
    scoped_flag(JitFlag flag, bool value) : flag(flag), before(jit_flag(flag)) {
        jit_set_flag(flag, value);
    }
    ~scoped_flag() { jit_set_flag(flag, before); }
    JitFlag flag;
    bool before;
};

template <typename Array, typename Value>
static bool equal(const Array &a, const std::vector<Value> &ref) {
    std::vector<Value> values(a.size());
    jit_memcpy(Array::Backend, values.data(), a.data(), values.size() * sizeof(Value));
    return values == ref;
}

template <typename Array, typename Value>
static Array load(const std::vector<Value> &v) {
    return Array::copy(v.data(), v.size());
}

TEST_WEBGPU(01_kernel_reuse) {
    /// The number of threads and the sizes of arrays aren't part of a kernel
    scoped_flag history(JitFlag::KernelHistory, true);
    bool first = true;
    for (uint32_t size : { 7u, 64u, 1000u, 70001u }) {
        UInt32 table = arange<UInt32>(size) * 3;
        table.eval();
        UInt32 last = opaque<UInt32>(size - 1); // Constants would be part of the kernel
        launches();

        UInt32 index = arange<UInt32>(size);
        UInt32 result = gather<UInt32>(table, last - index) + index;
        result.eval();
        auto kernels = launches();
        jit_assert(kernels.size() == 1 && kernels[0].type == KernelType::JIT);
        jit_assert(first || kernels[0].cache_hit);
        jit_assert(kernels[0].size == size);
        jit_assert(result.read(0) == 3 * (size - 1) && result.read(size - 1) == size - 1);

        // Built-in kernels, once each of them has been compiled
        jit_assert(hsum(result).read(0) == (uint32_t) (2 * (uint64_t) size * (size - 1)));
        launches();
        jit_assert(hsum(result + 1).read(0) ==
                   (uint32_t) (2 * (uint64_t) size * (size - 1) + size));
        for (auto &e : launches())
            jit_assert(first || e.cache_hit);
        first = false;
    }
}

TEST_WEBGPU(02_shared_bindings) {
    /// Kernels can access more arrays than a device has storage bindings
    scoped_flag history(JitFlag::KernelHistory, true);
    constexpr uint32_t n = 45;
    for (uint32_t size : { 3u, 301u }) {
        std::vector<UInt32> in(n), out(n), sums(n);
        std::vector<Mask> masks(n);
        for (uint32_t i = 0; i < n; ++i) {
            in[i] = arange<UInt32>(size + i % 5) * (i + 1);
            masks[i] = neq((arange<UInt32>(size) + i) % 3, 0u);
            sums[i] = full<UInt32>(i, 4);
            jit_var_schedule(in[i].index());
            jit_var_schedule(masks[i].index());
            sums[i].eval();
        }
        jit_eval();
        launches();

        UInt32 index = arange<UInt32>(size);
        for (uint32_t i = 0; i < n; ++i) {
            out[i] = select(masks[i], gather<UInt32>(in[i], index), 7u);
            scatter_reduce(ReduceOp::Add, sums[i], out[i], index % 4);
            jit_var_schedule(out[i].index());
        }
        jit_eval();
        auto kernels = launches();
        jit_assert(kernels.size() == 1 && kernels[0].cache_hit == (size == 301));

        for (uint32_t i = 0; i < n; ++i) {
            std::vector<uint32_t> ref(size), ref_sum(4, i);
            for (uint32_t j = 0; j < size; ++j) {
                ref[j] = (j + i) % 3 != 0 ? j * (i + 1) : 7;
                ref_sum[j % 4] += ref[j];
            }
            jit_assert(equal(out[i], ref) && equal(sums[i], ref_sum));
        }
    }
}

TEST_WEBGPU(03_large_launch) {
    /// One dimension of a dispatch only allows for 65535 * 64 threads
    uint32_t size = 65535 * 64 + 12345;
    UInt32 result = arange<UInt32>(size) ^ 0x5555u;
    result.eval();
    uint32_t ref = 0;
    for (uint32_t i = 0; i < size; ++i)
        ref += i ^ 0x5555u;
    jit_assert(hsum(result).read(0) == ref);
    jit_assert(result.read(size - 1) == ((size - 1) ^ 0x5555u));
}

TEST_WEBGPU(04_atomic_float_add) {
    /// Atomic additions must agree with regular ones, including special cases
    std::mt19937 rng(0);
    constexpr float inf = std::numeric_limits<float>::infinity(),
                    nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> special{ 0.f, -0.f, 1.f, -1.f, 1e-40f, -1e-40f, 3e38f, -3e38f, inf, -inf,
                                nan, 1.f + 0x1p-23f, 0x1p-24f, 0x1p-25f, 0x1p-126f, -0x1p-149f };
    uint32_t size = 20000;
    std::vector<float> a(size), b(size), ref(size);
    for (uint32_t i = 0; i < size; ++i) {
        uint32_t bits_a = rng(), exponent = (bits_a >> 23) & 0xff,
                 bits_b = (uint32_t) rng();
        if (i % 2) // Similar magnitudes lead to cancellation and rounding
            bits_b = (bits_b & 0x807fffffu) |
                     (std::min(std::max((int) exponent + (int) (rng() % 53) - 26, 0), 255) << 23);
        memcpy(&a[i], &bits_a, 4);
        memcpy(&b[i], &bits_b, 4);
        if (i < special.size() * special.size()) {
            a[i] = special[i / special.size()];
            b[i] = special[i % special.size()];
        }
        ref[i] = a[i] + b[i];
    }

    Float target = load<Float>(a);
    scatter_reduce(ReduceOp::Add, target, load<Float>(b), arange<UInt32>(size));
    std::vector<float> result(size);
    jit_memcpy(Backend, result.data(), target.data(), size * sizeof(float));
    for (uint32_t i = 0; i < size; ++i)
        jit_assert(memcmp(&result[i], &ref[i], 4) == 0 ||
                   (std::isnan(result[i]) && std::isnan(ref[i])));

    // Many threads update a few entries
    Float bins = zeros<Float>(3);
    scatter_reduce(ReduceOp::Add, bins, Float(arange<UInt32>(3000)), arange<UInt32>(3000) % 3);
    jit_assert(equal(bins, std::vector<float>{ 1498500.f, 1499500.f, 1500500.f }));
}

TEST_WEBGPU(05_atomic_integers) {
    uint32_t size = 5000;
    UInt32 index = arange<UInt32>(size);

    // Every thread reserves a different position
    UInt32 counter = zeros<UInt32>(2);
    UInt32 slot = scatter_inc(counter, index % 2);
    slot.eval();
    std::vector<uint32_t> slots(size);
    jit_memcpy(Backend, slots.data(), slot.data(), size * sizeof(uint32_t));
    std::vector<bool> seen(size);
    for (uint32_t i = 0; i < size; ++i) {
        uint32_t k = 2 * slots[i] + i % 2;
        jit_assert(k < size && !seen[k]);
        seen[k] = true;
    }
    jit_assert(equal(counter, std::vector<uint32_t>{ size / 2, size / 2 }));

    Int32 value = Int32(index) - 2000;
    Int32 minimum = full<Int32>(1000000, 3), maximum = full<Int32>(-1000000, 3);
    scatter_reduce(ReduceOp::Min, minimum, value, index % 3);
    scatter_reduce(ReduceOp::Max, maximum, value, index % 3);
    jit_var_schedule(minimum.index());
    jit_var_schedule(maximum.index());
    jit_eval();
    jit_assert(equal(minimum, std::vector<int32_t>{ -2000, -1999, -1998 }));
    jit_assert(equal(maximum, std::vector<int32_t>{ 2998, 2999, 2997 }));
}

TEST_WEBGPU(06_aliased_operands) {
    /// The target of a side effect can be among the operands
    uint32_t size = 100;
    std::vector<uint32_t> ref(size);
    for (uint32_t i = 0; i < size; ++i)
        ref[i] = size - 1 - i;

    UInt32 a = UInt32(size - 1) - arange<UInt32>(size);
    a.eval();
    scatter(a, a + 0, a);
    a.eval();
    jit_assert(a.read(0) == 0 && a.read(5) == 5 && a.read(size - 1) == size - 1);

    UInt32 b = load<UInt32>(ref);
    UInt32 old = scatter_inc(b, b);
    old.eval();
    for (uint32_t i = 0; i < size; ++i)
        ref[i]++;
    jit_assert(equal(b, ref) && old.read(0) == 0);

    // Different operations on one array have to run in order
    UInt32 c = zeros<UInt32>(4), index = arange<UInt32>(size);
    scatter_reduce(ReduceOp::Add, c, index, index % 4);
    scatter_reduce(ReduceOp::Max, c, index * 100, index % 2);
    c.eval();
    jit_assert(equal(c, std::vector<uint32_t>{ 9800, 9900, 1250, 1275 }));
}

/// The overflow of signed integers is undefined in C++, but not in Dr.Jit
template <typename T> static auto wrap(const T &value) {
    if constexpr (std::is_integral_v<T>)
        return (uint64_t) value;
    else
        return value;
}

/// Compare an operation on 64 bit integers with the native version
template <typename Value, typename Array, typename Func>
static void check_int64(const std::vector<Value> &x, const std::vector<Value> &y, Func func) {
    std::vector<Value> ref(x.size());
    for (size_t i = 0; i < x.size(); ++i)
        ref[i] = (Value) func(x[i], y[i]);
    jit_assert(equal(func(load<Array>(x), load<Array>(y)), ref));
}

template <typename Array> static void test_int64() {
    using Value = typename Array::Value;
    std::mt19937_64 rng(1);
    std::vector<Value> x(3000), y(x.size()), divisor(x.size()), shift(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = (Value) (rng() >> (rng() % 64));
        y[i] = i % 7 ? (Value) (rng() >> (rng() % 64)) : x[i];
        if (i % 3 == 0)
            y[i] = (Value) (0 - (uint64_t) y[i]);
        divisor[i] = y[i] == 0 ? 1 : y[i];
        shift[i] = (Value) (i % 64);
    }

    check_int64<Value, Array>(x, y, [](auto a, auto b) { return wrap(a) + wrap(b); });
    check_int64<Value, Array>(x, y, [](auto a, auto b) { return wrap(a) - wrap(b); });
    check_int64<Value, Array>(x, y, [](auto a, auto b) { return wrap(a) * wrap(b); });
    check_int64<Value, Array>(x, divisor, [](auto a, auto b) { return a / b; });
    check_int64<Value, Array>(x, divisor, [](auto a, auto b) { return a % b; });
    check_int64<Value, Array>(x, y, [](auto a, auto b) { return (a & b) ^ (a | ~b); });
    check_int64<Value, Array>(x, shift, [](auto a, auto b) { return (wrap(a) << b) ^ (a >> b); });

    auto compare = [&](auto func) {
        std::vector<uint8_t> ref(x.size());
        for (size_t i = 0; i < x.size(); ++i)
            ref[i] = (uint8_t) func(x[i], y[i]);
        JitArray<Array::Backend, bool> result = func(load<Array>(x), load<Array>(y));
        std::vector<uint8_t> values(x.size());
        jit_memcpy(Array::Backend, values.data(), result.data(), values.size());
        jit_assert(values == ref);
    };
    compare([](auto a, auto b) { return a < b; });
    compare([](auto a, auto b) { return a <= b; });
    compare([](auto a, auto b) { return !((a < b) | (b < a)); });

    // Conversions round to nearest
    std::vector<float> ref(x.size());
    std::transform(y.begin(), y.end(), ref.begin(), [](Value v) { return (float) v; });
    jit_assert(equal(JitArray<Array::Backend, float>(load<Array>(y)), ref));

    // Reductions
    Value total = 0, lowest = y[0], highest = y[0];
    for (Value v : y) {
        total = (Value) ((uint64_t) total + (uint64_t) v);
        lowest = std::min(lowest, v);
        highest = std::max(highest, v);
    }
    Array values = load<Array>(y);
    jit_assert(hsum(values).read(0) == total && hmin(values).read(0) == lowest &&
               hmax(values).read(0) == highest);
}

/// Many additions within one kernel. Some compilers then mix up the carries.
template <typename Array> static void test_int64_carry() {
    using Value = typename Array::Value;
    constexpr int Size = 5;
    std::vector<Array> x, result;
    std::vector<Value> ref;
    for (int i = 0; i < Size; ++i)
        x.push_back(opaque<Array>((Value) i));
    for (int i = 0; i < Size * Size * Size; ++i) {
        int a = i % Size, b = i / Size % Size, c = i / (Size * Size);
        result.push_back(x[a] * x[b] + Array((Value) c));
        result.push_back(Array((Value) a) * x[b] - x[c]);
        ref.push_back((Value) (a * b + c));
        ref.push_back((Value) (a * b - c));
    }
    for (Array &r : result)
        r.schedule();
    jit_eval();
    for (size_t i = 0; i < ref.size(); ++i)
        jit_assert(result[i].read(0) == ref[i]);
}

TEST_WEBGPU(07_int64) {
    test_int64<Array<uint64_t>>();
    test_int64<Array<int64_t>>();
    test_int64_carry<Array<uint64_t>>();
    test_int64_carry<Array<int64_t>>();
}

TEST_WEBGPU(08_device_arrays) {
    /// Results stay on the device until the program accesses them
    UInt32 result;
    {
        scoped_flag forbid(JitFlag::ForbidSynchronization, true);
        UInt32 a = arange<UInt32>(5000);
        a.eval();
        Mask odd = eq(a & 1u, 1u);
        odd.eval();
        UInt32 b = select(odd, a, 0u);
        b.eval();
        UInt32 blocks = block_sum(b, 10);
        scatter(blocks, UInt32(1), UInt32(0));
        blocks.eval();
        result = hsum(blocks);

        bool raised = false;
        try {
            result.read(0);
        } catch (const std::exception &) {
            raised = true;
        }
        jit_assert(raised);
    }
    jit_assert(result.read(0) == 2500 * 2500 - 25 + 1);

    // Reading and writing a few entries does not affect the others
    Mask mask = eq(arange<UInt32>(2000000) % 3, 0u);
    mask.eval();
    for (uint32_t i : { 7u, 9u, 1999999u }) {
        bool before = mask.read(i);
        jit_assert(before == (i % 3 == 0));
        mask.write(i, !before);
        jit_assert(mask.read(i) == !before);
    }
    jit_assert(hsum(UInt32(mask)).read(0) == 666667 - 1 + 2);
    jit_assert(mask.data()[7] && !mask.data()[9] && mask.data()[12]);

    // The program may modify an array through its pointer
    UInt32 c = arange<UInt32>(10);
    c.eval();
    c.data()[3] = 100;
    jit_assert((c + 1).read(3) == 101);
}

TEST_WEBGPU(09_unsupported) {
    /// Unsupported types and operations raise an exception, and work continues
    auto raises = [](auto func) {
        try {
            func();
        } catch (const std::exception &) {
            return true;
        }
        return false;
    };
    jit_assert(raises([] { Array<double> x = arange<Array<double>>(3); (x + 1).eval(); }));
    jit_assert(raises([] { Array<int8_t> x = Array<int8_t>(3); (x + 1).eval(); }));
    jit_assert(raises([] {
        Float x = zeros<Float>(3);
        scatter_reduce(ReduceOp::Mul, x, Float(2), UInt32(0));
    }));
    jit_assert(raises([] {
        Array<uint64_t> x = zeros<Array<uint64_t>>(3);
        scatter_reduce(ReduceOp::Add, x, Array<uint64_t>(2), UInt32(0));
    }));
    jit_assert(hsum(arange<UInt32>(10)).read(0) == 45);
}
