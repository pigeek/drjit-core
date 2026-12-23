/*
    src/webgpu_core.h -- Building blocks of the WebGPU backend

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#pragma once

#include "webgpu.h"
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <webgpu/webgpu.h>

/// Threads per workgroup
constexpr uint32_t WebGPUGroupSize = 64;

// ----------------------------------------------------------------------------
// Reference-counted handles
// ----------------------------------------------------------------------------

template <auto Release> struct WebGPURelease {
    template <typename T> void operator()(T *handle) const { Release(handle); }
};

template <typename T, auto Release>
using WebGPUHandle = std::unique_ptr<std::remove_pointer_t<T>, WebGPURelease<Release>>;

using WebGPUBufferRef   = WebGPUHandle<WGPUBuffer, wgpuBufferRelease>;
using WebGPUPipelineRef = WebGPUHandle<WGPUComputePipeline, wgpuComputePipelineRelease>;

// ----------------------------------------------------------------------------
// Device (webgpu_core.cpp)
// ----------------------------------------------------------------------------

/// An array on the device. It consists of 32 bit words. Masks take one word per
/// entry, while the core stores them as bytes.
struct WebGPUArray {
    WebGPUBufferRef buffer;
    size_t host_bytes;
    bool mask;
    bool host_valid;

    size_t bytes() const { return mask ? host_bytes * 4 : host_bytes; }
};

/// Compiled version of a built-in kernel (see webgpu_kernels.h)
struct WebGPUBuiltin {
    XXH128_hash_t hash;
    WebGPUPipelineRef pipeline;
};

struct WebGPUDevice {
    WebGPUHandle<WGPUInstance, wgpuInstanceRelease> instance;
    WebGPUHandle<WGPUDevice, wgpuDeviceRelease> device;
    WebGPUHandle<WGPUQueue, wgpuQueueRelease> queue;
    WGPULimits limits = WGPU_LIMITS_INIT;

    /// Launch parameters. The queue orders updates and launches, hence a single
    /// buffer is enough.
    WebGPUBufferRef uniforms;

    /// Arrays by the address of their host allocation
    std::map<uintptr_t, WebGPUArray> arrays;

    /// Built-in kernels by their source code
    std::map<std::string, WebGPUBuiltin> builtins;
};

/// The device, which is available after \ref jitc_webgpu_init()
extern WebGPUDevice &jitc_webgpu_device();

/// Suspend the calling thread until an asynchronous operation has completed
extern void jitc_webgpu_wait(WGPUFuture future);

/// Raise an exception if the device has reported an error
extern void jitc_webgpu_check_device();

/// Number of workgroups in a two-dimensional dispatch
struct WebGPUGrid {
    uint32_t x, y;
};

/// Arrange a number of workgroups. One dimension allows for 65535 of them.
extern WebGPUGrid jitc_webgpu_grid(uint32_t groups);

/// A buffer as seen by a shader. Sizes are in bytes.
struct WebGPUBinding {
    WGPUBuffer buffer;
    size_t size;
};

/// Submit a compute pass. The bindings are numbered consecutively. They are
/// followed by a uniform buffer with the given parameters.
extern void jitc_webgpu_dispatch(WGPUComputePipeline pipeline, WebGPUGrid grid,
                                 const std::vector<WebGPUBinding> &bindings,
                                 std::vector<uint32_t> params);

/// Record and submit commands
template <typename Func> void jitc_webgpu_submit(Func record) {
    WebGPUDevice &d = jitc_webgpu_device();
    WebGPUHandle<WGPUCommandEncoder, wgpuCommandEncoderRelease> encoder(
        wgpuDeviceCreateCommandEncoder(d.device.get(), nullptr));
    record(encoder.get());
    WebGPUHandle<WGPUCommandBuffer, wgpuCommandBufferRelease> commands(
        wgpuCommandEncoderFinish(encoder.get(), nullptr));
    WGPUCommandBuffer handle = commands.get();
    wgpuQueueSubmit(d.queue.get(), 1, &handle);
    jitc_webgpu_check_device();
}

// ----------------------------------------------------------------------------
// Memory (webgpu_mem.cpp)
// ----------------------------------------------------------------------------

/// Allocate a buffer that shaders can access
extern WebGPUBufferRef jitc_webgpu_alloc(size_t bytes);

/// Allocate an array without associating it with a host allocation
extern WebGPUArray jitc_webgpu_alloc_array(size_t size, VarType type);

/// Copy between buffers. The offset applies to the source.
extern void jitc_webgpu_copy_buffer(WGPUBuffer src, size_t offset, WGPUBuffer dst, size_t bytes);

/// Copy between an array and host memory
extern void jitc_webgpu_upload(const WebGPUArray &dst, const void *src);
extern void jitc_webgpu_download(void *dst, const WebGPUArray &src);

/// Read words from a buffer
extern void jitc_webgpu_read(void *dst, WGPUBuffer src, size_t offset, size_t bytes);

/// The array of a host allocation, or null if it only exists on the host
extern WebGPUArray *jitc_webgpu_find(const void *ptr);

/// Associate an array with a host allocation
extern WebGPUArray &jitc_webgpu_adopt(void *ptr, WebGPUArray &&array);

/// Make the host copy of a range current. Give up the device buffer if the
/// caller is about to write.
extern void jitc_webgpu_to_host(const void *ptr, size_t bytes, bool write);

/// Copy a range to host memory
extern void jitc_webgpu_peek(void *dst, const void *src, size_t bytes);

/// Overwrite a single entry
extern void jitc_webgpu_poke(void *dst, const void *src, size_t bytes);

/// Raise an exception if waiting for the device is currently not allowed
extern void jitc_webgpu_check_sync(const char *what);

// ----------------------------------------------------------------------------
// Layout of kernel parameters (webgpu_eval.cpp)
// ----------------------------------------------------------------------------

/// How a kernel uses an array. WGSL needs to know this for the declaration.
enum class WebGPUAccess : uint8_t { Read, Write, AtomicUInt, AtomicInt };

/**
 * Kernels can have more parameters than a device has storage bindings. In that
 * case, arrays with the same kind of access share a binding, and are copied
 * into place around the launch.
 *
 * Code generation and launches compute the layout independently. The positions
 * and sizes within a binding are launch parameters, so that a kernel does not
 * depend on them.
 */
struct WebGPULayout {
    struct Binding {
        WebGPUAccess access;
        uint64_t words;
    };

    struct Slot {
        uint32_t binding;
        uint32_t start;
    };

    explicit WebGPULayout(size_t params);

    /// Assign the next parameter
    void add(WebGPUAccess access, uint64_t words);

    /// Do parameters share bindings?
    bool shared;

    std::vector<Binding> bindings;
    std::vector<Slot> slots;
};
