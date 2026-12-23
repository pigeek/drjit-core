/*
    src/webgpu_mem.cpp -- Arrays of the WebGPU backend

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#include "webgpu_core.h"
#include "log.h"
#include "var.h"

using ArrayMap = std::map<uintptr_t, WebGPUArray>;

// ----------------------------------------------------------------------------
// Buffers
// ----------------------------------------------------------------------------

static WebGPUBufferRef webgpu_create_buffer(size_t bytes, WGPUBufferUsage usage) {
    WebGPUDevice &d = jitc_webgpu_device();
    WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
    desc.size = bytes;
    desc.usage = usage;
    WebGPUBufferRef buffer(wgpuDeviceCreateBuffer(d.device.get(), &desc));
    jitc_webgpu_check_device();
    if (!buffer)
        jitc_raise("jit_webgpu_alloc(): could not allocate %zu bytes", bytes);
    return buffer;
}

WebGPUBufferRef jitc_webgpu_alloc(size_t bytes) {
    const WGPULimits &limits = jitc_webgpu_device().limits;
    if (bytes > limits.maxStorageBufferBindingSize || bytes > limits.maxBufferSize)
        jitc_raise("jit_webgpu_alloc(): an array of %zu bytes exceeds the limits of the device",
                   bytes);
    return webgpu_create_buffer(bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc |
                                       WGPUBufferUsage_CopyDst);
}

WebGPUArray jitc_webgpu_alloc_array(size_t size, VarType type) {
    WebGPUArray a;
    a.host_bytes = size * type_size[(int) type];
    a.mask = type == VarType::Bool;
    a.host_valid = false;
    a.buffer = jitc_webgpu_alloc(a.bytes());
    return a;
}

void jitc_webgpu_copy_buffer(WGPUBuffer src, size_t offset, WGPUBuffer dst, size_t bytes) {
    jitc_webgpu_submit([&](WGPUCommandEncoder encoder) {
        wgpuCommandEncoderCopyBufferToBuffer(encoder, src, offset, dst, 0, bytes);
    });
}

void jitc_webgpu_check_sync(const char *what) {
    if (jitc_flag(JitFlag::ForbidSynchronization))
        jitc_raise("%s requires synchronization with the WebGPU device, which "
                   "the flag JitFlag.ForbidSynchronization rules out.", what);
}

/// Copy a range to host memory, and call 'func' with its contents
template <typename Func>
static void webgpu_map(WGPUBuffer src, size_t offset, size_t bytes, Func func) {
    jitc_webgpu_check_sync("Reading an array");

    WebGPUBufferRef staging =
        webgpu_create_buffer(bytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    jitc_webgpu_copy_buffer(src, offset, staging.get(), bytes);

    WGPUBufferMapCallbackInfo info = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    info.mode = WGPUCallbackMode_WaitAnyOnly;
    info.callback = [](WGPUMapAsyncStatus, WGPUStringView, void *, void *) {};
    jitc_webgpu_wait(wgpuBufferMapAsync(staging.get(), WGPUMapMode_Read, 0, bytes, info));
    jitc_webgpu_check_device();

    const void *data = wgpuBufferGetConstMappedRange(staging.get(), 0, bytes);
    if (!data)
        jitc_raise("jit_webgpu_map(): could not read %zu bytes", bytes);
    func((const uint32_t *) data);
}

void jitc_webgpu_read(void *dst, WGPUBuffer src, size_t offset, size_t bytes) {
    webgpu_map(src, offset, bytes, [&](const uint32_t *words) { memcpy(dst, words, bytes); });
}

/// Copy a range of an array. Its position and size refer to the host version.
static void webgpu_download(void *dst, const WebGPUArray &src, size_t offset, size_t bytes) {
    size_t scale = src.mask ? 4 : 1;
    webgpu_map(src.buffer.get(), offset * scale, bytes * scale, [&](const uint32_t *words) {
        if (src.mask) {
            for (size_t i = 0; i < bytes; ++i)
                ((uint8_t *) dst)[i] = words[i] != 0;
        } else {
            memcpy(dst, words, bytes);
        }
    });
}

void jitc_webgpu_download(void *dst, const WebGPUArray &src) {
    webgpu_download(dst, src, 0, src.host_bytes);
}

void jitc_webgpu_upload(const WebGPUArray &dst, const void *src) {
    std::vector<uint32_t> words;
    if (dst.mask) {
        const uint8_t *mask = (const uint8_t *) src;
        words.assign(mask, mask + dst.host_bytes);
        src = words.data();
    }
    wgpuQueueWriteBuffer(jitc_webgpu_device().queue.get(), dst.buffer.get(), 0, src, dst.bytes());
}

// ----------------------------------------------------------------------------
// Association with host allocations
// ----------------------------------------------------------------------------

/// Find the array that contains an address
static ArrayMap::iterator webgpu_find_containing(const void *ptr) {
    ArrayMap &arrays = jitc_webgpu_device().arrays;
    auto it = arrays.upper_bound((uintptr_t) ptr);
    if (it == arrays.begin())
        return arrays.end();
    --it;
    return (uintptr_t) ptr - it->first < it->second.host_bytes ? it : arrays.end();
}

WebGPUArray *jitc_webgpu_find(const void *ptr) {
    ArrayMap &arrays = jitc_webgpu_device().arrays;
    auto it = arrays.find((uintptr_t) ptr);
    return it != arrays.end() ? &it->second : nullptr;
}

WebGPUArray &jitc_webgpu_adopt(void *ptr, WebGPUArray &&array) {
    auto [it, inserted] =
        jitc_webgpu_device().arrays.emplace((uintptr_t) ptr, std::move(array));
    if (!inserted)
        jitc_fail("jit_webgpu_adopt(): " DRJIT_PTR " already has a device buffer", (uintptr_t) ptr);
    return it->second;
}

void jitc_webgpu_to_host(const void *ptr, size_t bytes, bool write) {
    ArrayMap &arrays = jitc_webgpu_device().arrays;
    auto it = webgpu_find_containing(ptr);
    if (it == arrays.end())
        return;

    WebGPUArray &a = it->second;
    if (bytes > a.host_bytes - ((uintptr_t) ptr - it->first))
        jitc_fail("jit_webgpu_to_host(): access beyond the end of an array");
    if (!a.host_valid) {
        jitc_webgpu_download((void *) it->first, a);
        a.host_valid = true;
    }
    if (write)
        arrays.erase(it);
}

void jitc_webgpu_peek(void *dst, const void *src, size_t bytes) {
    // Waiting for the device takes longer than a transfer of this size. Obtain
    // the entire array in this case, since further accesses are likely.
    constexpr size_t small = 1024 * 1024;

    auto it = webgpu_find_containing(src);
    if (it != jitc_webgpu_device().arrays.end()) {
        const WebGPUArray &a = it->second;
        size_t offset = (uintptr_t) src - it->first;
        bool words = a.mask || (offset % 4 == 0 && bytes % 4 == 0);
        if (!a.host_valid && a.host_bytes > small && bytes < a.host_bytes - offset && words) {
            webgpu_download(dst, a, offset, bytes);
            return;
        }
        jitc_webgpu_to_host(src, bytes, /*write=*/false);
    }
    memcpy(dst, src, bytes);
}

void jitc_webgpu_poke(void *dst, const void *src, size_t bytes) {
    auto it = webgpu_find_containing(dst);
    if (it != jitc_webgpu_device().arrays.end()) {
        const WebGPUArray &a = it->second;
        size_t offset = (uintptr_t) dst - it->first;
        uint32_t entry = a.mask && *(const uint8_t *) src != 0;
        wgpuQueueWriteBuffer(jitc_webgpu_device().queue.get(), a.buffer.get(),
                             a.mask ? offset * 4 : offset, a.mask ? &entry : src,
                             a.mask ? 4 : bytes);
        if (!a.host_valid)
            return;
    }
    memcpy(dst, src, bytes);
}

void jitc_webgpu_attach(void *ptr, size_t size, VarType type, bool initialized) {
    WebGPUArray a = jitc_webgpu_alloc_array(size, type);
    if (initialized)
        jitc_webgpu_upload(a, ptr);
    a.host_valid = initialized;
    jitc_webgpu_adopt(ptr, std::move(a));
}

void jitc_webgpu_copy(void *dst, const void *src, size_t size, VarType type, bool from_host) {
    WebGPUArray a = jitc_webgpu_alloc_array(size, type);

    if (!from_host) {
        auto it = webgpu_find_containing(src);
        if (it != jitc_webgpu_device().arrays.end() && it->second.mask == a.mask) {
            const WebGPUArray &b = it->second;
            size_t offset = (uintptr_t) src - it->first;
            // The device copies words. Ranges of masks always consist of words.
            if (a.host_bytes <= b.host_bytes - offset && (a.mask || offset % 4 == 0)) {
                jitc_webgpu_copy_buffer(b.buffer.get(), a.mask ? offset * 4 : offset,
                                        a.buffer.get(), a.bytes());
                jitc_webgpu_adopt(dst, std::move(a));
                return;
            }
        }
        jitc_webgpu_to_host(src, a.host_bytes, /*write=*/false);
    }

    jitc_webgpu_upload(a, src);
    memcpy(dst, src, a.host_bytes);
    a.host_valid = true;
    jitc_webgpu_adopt(dst, std::move(a));
}

void jitc_webgpu_expose(void *ptr) { jitc_webgpu_to_host(ptr, 0, /*write=*/true); }

void jitc_webgpu_release(void *ptr) { jitc_webgpu_device().arrays.erase((uintptr_t) ptr); }
