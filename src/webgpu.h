/*
    src/webgpu.h -- Interface between the core and the WebGPU backend

    The backend runs through Dawn on the desktop and through the browser's own
    implementation when compiled with Emscripten.

    All rights reserved. Use of this source code is governed by a BSD-style
    license that can be found in the LICENSE file.
*/

#pragma once

#include "internal.h"

#if defined(DRJIT_ENABLE_WEBGPU)

struct ScheduledGroup;

/// Stands for the device in kernel cache keys. LLVM uses -1.
constexpr int WebGPUDeviceID = -2;

// ----------------------------------------------------------------------------
// Device (webgpu_core.cpp)
// ----------------------------------------------------------------------------

/// Open the device. Returns 'false' if there is no suitable one.
extern bool jitc_webgpu_init();
extern void jitc_webgpu_shutdown();

/// Wait for all submitted work
extern void jitc_webgpu_sync();

/// Compile WGSL into a kernel, and release a kernel
extern void jitc_webgpu_compile(const char *source, Kernel &kernel);
extern void jitc_webgpu_free(const Kernel &kernel);

// ----------------------------------------------------------------------------
// Memory (webgpu_mem.cpp)
//
// The core refers to an array by the address of a host allocation. The backend
// associates such an address with a buffer on the device. The host copy may be
// stale until someone asks for it.
// ----------------------------------------------------------------------------

/// Associate a new device buffer with a host allocation. Uploads the current
/// contents if 'initialized' is set.
extern void jitc_webgpu_attach(void *ptr, size_t size, VarType type, bool initialized);

/// Like \ref jitc_webgpu_attach(), but copies the contents from 'src', on the
/// device if possible
extern void jitc_webgpu_copy(void *dst, const void *src, size_t size, VarType type,
                             bool from_host);

/// Update the host copy and give up the device buffer, since the caller may
/// modify the contents through the pointer
extern void jitc_webgpu_expose(void *ptr);

/// Drop the device buffer of an allocation that the core releases
extern void jitc_webgpu_release(void *ptr);

// ----------------------------------------------------------------------------
// Code generation (webgpu_eval.cpp) and execution (webgpu_ts.cpp)
// ----------------------------------------------------------------------------

/// Types that the backend can represent. WGSL has no 64 bit integers, hence
/// these are emulated by pairs of 32 bit words.
inline bool jitc_webgpu_supports(VarType type) {
    return type == VarType::Bool || type == VarType::Float32 ||
           type == VarType::Int32 || type == VarType::UInt32 ||
           type == VarType::Int64 || type == VarType::UInt64;
}

/// Raise an exception if the backend cannot represent a new variable. Releases
/// what the variable refers to in that case.
extern void jitc_webgpu_check(const Variable &v);

extern void jitc_webgpu_assemble(ScheduledGroup group);
extern ThreadState *jitc_webgpu_thread_state();

/// Return the indices of the nonzero entries as a new variable
extern uint32_t jitc_webgpu_var_compress(const uint8_t *in, uint32_t size);

#endif
