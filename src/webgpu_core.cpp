/*
    src/webgpu_core.cpp -- WebGPU device, compilation and dispatch

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#include "webgpu_core.h"
#include "log.h"
#include <algorithm>
#include <mutex>
#include <string>

/// Not destroyed when the process exits without a shutdown, since the graphics
/// driver may already be gone at this point
static WebGPUDevice *webgpu_device = nullptr;

/// The device reports errors from other threads and outside of calls
static std::mutex webgpu_error_mutex;
static std::string webgpu_error;

static std::string to_string(WGPUStringView view) {
    if (!view.data)
        return "";
    return view.length == WGPU_STRLEN ? std::string(view.data)
                                      : std::string(view.data, view.length);
}

static void webgpu_set_error(WGPUStringView message) {
    std::lock_guard<std::mutex> guard(webgpu_error_mutex);
    if (webgpu_error.empty())
        webgpu_error = to_string(message);
}

void jitc_webgpu_check_device() {
    std::lock_guard<std::mutex> guard(webgpu_error_mutex);
    if (!webgpu_error.empty())
        jitc_raise("WebGPU: the device reported an error, a full shutdown is "
                   "required: %s", webgpu_error.c_str());
}

WebGPUDevice &jitc_webgpu_device() { return *webgpu_device; }

// ----------------------------------------------------------------------------
// Asynchronous operations
// ----------------------------------------------------------------------------

static void webgpu_wait(WGPUInstance instance, WGPUFuture future) {
    WGPUFutureWaitInfo info = WGPU_FUTURE_WAIT_INFO_INIT;
    info.future = future;

#if defined(DRJIT_SUSPENDABLE)
    jitc_suspended = true;
#endif
    WGPUWaitStatus status = wgpuInstanceWaitAny(instance, 1, &info, UINT64_MAX);
#if defined(DRJIT_SUSPENDABLE)
    jitc_suspended = false;
#endif

    if (status != WGPUWaitStatus_Success)
        jitc_raise("WebGPU: waiting for the device failed (status %u)", (uint32_t) status);
}

void jitc_webgpu_wait(WGPUFuture future) {
    webgpu_wait(webgpu_device->instance.get(), future);
}

/// Outcome of an asynchronous operation
template <typename T> struct Result {
    T value{};
    std::string message;
};

/// Fill in a callback structure so that it stores the outcome in 'result'
template <typename Info, typename T> Info store_result(Info info, Result<T> &result) {
    info.mode = WGPUCallbackMode_WaitAnyOnly;
    info.userdata1 = &result;
    info.callback = [](auto, T value, WGPUStringView message, void *result, void *) {
        *(Result<T> *) result = { value, to_string(message) };
    };
    return info;
}

// ----------------------------------------------------------------------------
// Initialization
// ----------------------------------------------------------------------------

/// Raise an exception for software implementations, unless the user wants them
static void webgpu_check_adapter(WGPUAdapter adapter) {
    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    if (wgpuAdapterGetInfo(adapter, &info) != WGPUStatus_Success)
        jitc_raise("jit_webgpu_init(): could not identify the adapter");

    std::string name = to_string(info.vendor) + " " + to_string(info.architecture) + " " +
                       to_string(info.device);
    bool cpu = info.adapterType == WGPUAdapterType_CPU;
    wgpuAdapterInfoFreeMembers(info);
    jitc_log(Info, "jit_webgpu_init(): found \"%s\"%s", name.c_str(), cpu ? " (software)" : "");

    const char *allow_cpu = getenv("DRJIT_WEBGPU_ALLOW_CPU");
    if (cpu && !(allow_cpu && strcmp(allow_cpu, "1") == 0))
        jitc_raise("jit_webgpu_init(): \"%s\" is a software implementation. Set the "
                   "environment variable DRJIT_WEBGPU_ALLOW_CPU=1 to use it.", name.c_str());
}

static void webgpu_open_device() {
    auto d = std::make_unique<WebGPUDevice>();

    WGPUInstanceFeatureName timed_wait = WGPUInstanceFeatureName_TimedWaitAny;
    WGPUInstanceDescriptor instance_desc = WGPU_INSTANCE_DESCRIPTOR_INIT;
    instance_desc.requiredFeatureCount = 1;
    instance_desc.requiredFeatures = &timed_wait;
    d->instance.reset(wgpuCreateInstance(&instance_desc));
    if (!d->instance)
        jitc_raise("jit_webgpu_init(): could not create an instance");

    WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    options.powerPreference = WGPUPowerPreference_HighPerformance;
    Result<WGPUAdapter> adapter_result;
    webgpu_wait(d->instance.get(), wgpuInstanceRequestAdapter(
        d->instance.get(), &options,
        store_result(WGPURequestAdapterCallbackInfo WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT,
                     adapter_result)));
    WebGPUHandle<WGPUAdapter, wgpuAdapterRelease> adapter(adapter_result.value);
    if (!adapter)
        jitc_raise("jit_webgpu_init(): no adapter: %s", adapter_result.message.c_str());
    webgpu_check_adapter(adapter.get());

    // Request what the adapter offers. The defaults are the portable minimum.
    WGPULimits limits = WGPU_LIMITS_INIT;
    if (wgpuAdapterGetLimits(adapter.get(), &limits) != WGPUStatus_Success)
        jitc_raise("jit_webgpu_init(): could not query the limits of the adapter");
    WGPULimits required = WGPU_LIMITS_INIT;
    required.maxStorageBuffersPerShaderStage = limits.maxStorageBuffersPerShaderStage;
    required.maxStorageBufferBindingSize = limits.maxStorageBufferBindingSize;
    required.maxBufferSize = limits.maxBufferSize;

    WGPUDeviceDescriptor desc = WGPU_DEVICE_DESCRIPTOR_INIT;
    desc.requiredLimits = &required;
    desc.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
    desc.deviceLostCallbackInfo.callback =
        [](WGPUDevice const *, WGPUDeviceLostReason reason, WGPUStringView message, void *, void *) {
            if (reason == WGPUDeviceLostReason_Unknown)
                webgpu_set_error(message);
        };
    desc.uncapturedErrorCallbackInfo.callback =
        [](WGPUDevice const *, WGPUErrorType, WGPUStringView message, void *, void *) {
            webgpu_set_error(message);
        };

    webgpu_error.clear();
    Result<WGPUDevice> device_result;
    webgpu_wait(d->instance.get(), wgpuAdapterRequestDevice(
        adapter.get(), &desc,
        store_result(WGPURequestDeviceCallbackInfo WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT,
                     device_result)));
    d->device.reset(device_result.value);
    if (!d->device)
        jitc_raise("jit_webgpu_init(): no device: %s", device_result.message.c_str());
    d->queue.reset(wgpuDeviceGetQueue(d->device.get()));
    if (wgpuDeviceGetLimits(d->device.get(), &d->limits) != WGPUStatus_Success)
        jitc_raise("jit_webgpu_init(): could not query the limits of the device");

    WGPUBufferDescriptor uniform_desc = WGPU_BUFFER_DESCRIPTOR_INIT;
    uniform_desc.size = d->limits.maxUniformBufferBindingSize;
    uniform_desc.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
    d->uniforms.reset(wgpuDeviceCreateBuffer(d->device.get(), &uniform_desc));

    jitc_log(Info, "jit_webgpu_init(): %u storage bindings of up to %s",
             d->limits.maxStorageBuffersPerShaderStage,
             std::string(jitc_mem_string((size_t) d->limits.maxStorageBufferBindingSize)).c_str());
    webgpu_device = d.release();
}

bool jitc_webgpu_init() {
    if (!webgpu_device) {
        try {
            webgpu_open_device();
        } catch (const std::exception &e) {
            jitc_log(Warn, "%s", e.what());
        }
    }
    return webgpu_device != nullptr;
}

void jitc_webgpu_shutdown() {
    delete webgpu_device;
    webgpu_device = nullptr;
}

void jitc_webgpu_sync() {
    WGPUQueueWorkDoneCallbackInfo info = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
    info.mode = WGPUCallbackMode_WaitAnyOnly;
    info.callback = [](WGPUQueueWorkDoneStatus, WGPUStringView, void *, void *) {};
    jitc_webgpu_wait(wgpuQueueOnSubmittedWorkDone(webgpu_device->queue.get(), info));
    jitc_webgpu_check_device();
}

// ----------------------------------------------------------------------------
// Compilation
// ----------------------------------------------------------------------------

void jitc_webgpu_compile(const char *source, Kernel &kernel) {
    WGPUDevice device = webgpu_device->device.get();

    WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
    wgsl.code = { source, WGPU_STRLEN };
    WGPUShaderModuleDescriptor module_desc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    module_desc.nextInChain = &wgsl.chain;

    // An error scope keeps a malformed shader from invalidating the device
    wgpuDevicePushErrorScope(device, WGPUErrorFilter_Validation);
    WebGPUHandle<WGPUShaderModule, wgpuShaderModuleRelease> module(
        wgpuDeviceCreateShaderModule(device, &module_desc));
    Result<WGPUErrorType> validation;
    jitc_webgpu_wait(wgpuDevicePopErrorScope(
        device, store_result(WGPUPopErrorScopeCallbackInfo WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT,
                             validation)));
    if (validation.value != WGPUErrorType_NoError)
        jitc_raise("jit_webgpu_compile(): %s\n\n%s", validation.message.c_str(), source);

    WGPUComputePipelineDescriptor desc = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    desc.compute.module = module.get();
    Result<WGPUComputePipeline> pipeline;
    jitc_webgpu_wait(wgpuDeviceCreateComputePipelineAsync(
        device, &desc,
        store_result(WGPUCreateComputePipelineAsyncCallbackInfo
                         WGPU_CREATE_COMPUTE_PIPELINE_ASYNC_CALLBACK_INFO_INIT, pipeline)));
    if (!pipeline.value)
        jitc_raise("jit_webgpu_compile(): %s\n\n%s", pipeline.message.c_str(), source);
    kernel.data = pipeline.value;
}

void jitc_webgpu_free(const Kernel &kernel) {
    wgpuComputePipelineRelease((WGPUComputePipeline) kernel.data);
}

// ----------------------------------------------------------------------------
// Dispatch
// ----------------------------------------------------------------------------

WebGPUGrid jitc_webgpu_grid(uint32_t groups) {
    uint32_t limit = webgpu_device->limits.maxComputeWorkgroupsPerDimension,
             y = (groups + limit - 1) / limit;
    if (y > limit)
        jitc_raise("jit_webgpu_grid(): cannot launch %u workgroups", groups);
    return { (groups + y - 1) / y, y };
}

void jitc_webgpu_dispatch(WGPUComputePipeline pipeline, WebGPUGrid grid,
                          const std::vector<WebGPUBinding> &bindings,
                          std::vector<uint32_t> params) {
    WebGPUDevice &d = *webgpu_device;

    // WGSL aligns the elements of uniform arrays to 16 bytes
    params.resize((params.size() + 3) / 4 * 4);
    size_t uniform_bytes = params.size() * sizeof(uint32_t);
    if (uniform_bytes > d.limits.maxUniformBufferBindingSize)
        jitc_raise("jit_webgpu_dispatch(): too many kernel parameters");
    wgpuQueueWriteBuffer(d.queue.get(), d.uniforms.get(), 0, params.data(), uniform_bytes);

    std::vector<WGPUBindGroupEntry> entries;
    auto bind = [&](WGPUBuffer buffer, size_t size) {
        WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
        entry.binding = (uint32_t) entries.size();
        entry.buffer = buffer;
        entry.size = size;
        entries.push_back(entry);
    };
    for (const WebGPUBinding &b : bindings)
        bind(b.buffer, b.size);
    bind(d.uniforms.get(), uniform_bytes);

    WebGPUHandle<WGPUBindGroupLayout, wgpuBindGroupLayoutRelease> layout(
        wgpuComputePipelineGetBindGroupLayout(pipeline, 0));
    WGPUBindGroupDescriptor group_desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    group_desc.layout = layout.get();
    group_desc.entryCount = entries.size();
    group_desc.entries = entries.data();
    WebGPUHandle<WGPUBindGroup, wgpuBindGroupRelease> group(
        wgpuDeviceCreateBindGroup(d.device.get(), &group_desc));

    jitc_webgpu_submit([&](WGPUCommandEncoder encoder) {
        WebGPUHandle<WGPUComputePassEncoder, wgpuComputePassEncoderRelease> pass(
            wgpuCommandEncoderBeginComputePass(encoder, nullptr));
        wgpuComputePassEncoderSetPipeline(pass.get(), pipeline);
        wgpuComputePassEncoderSetBindGroup(pass.get(), 0, group.get(), 0, nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(pass.get(), grid.x, grid.y, 1);
        wgpuComputePassEncoderEnd(pass.get());
    });
}
