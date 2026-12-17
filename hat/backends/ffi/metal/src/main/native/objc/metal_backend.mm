/*
 * Copyright (c) 2026, Oracle and/or its affiliates. All rights reserved.
 * DO NOT ALTER OR REMOVE COPYRIGHT NOTICES OR THIS FILE HEADER.
 *
 * This code is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License version 2 only, as
 * published by the Free Software Foundation.  Oracle designates this
 * particular file as subject to the "Classpath" exception as provided
 * by Oracle in the LICENSE file that accompanied this code.
 *
 * This code is distributed in the hope that it will be useful, but WITHOUT
 * ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
 * FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
 * version 2 for more details (a copy is included in the LICENSE file that
 * accompanied this code).
 *
 * You should have received a copy of the GNU General Public License version
 * 2 along with this work; if not, write to the Free Software Foundation,
 * Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * Please contact Oracle, 500 Oracle Parkway, Redwood Shores, CA 94065 USA
 * or visit www.oracle.com if you need additional information or have any
 * questions.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_backend.h"
#include "shared.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <utility>

namespace {

constexpr unsigned MaxBufferBindings = 31;
constexpr unsigned ReusableStagingSlots = 4;
constexpr size_t MaxReusableBufferBytes = 512 * 1024;
constexpr uint64_t CompletionWaitMilliseconds = 2;

struct DispatchQueue {
    id<MTLCommandQueue> queue = nil;
    std::mutex staging_lock;
    std::array<id<MTLBuffer>, ReusableStagingSlots> staging{};
    id<MTLSharedEvent> completion = nil;
    uint64_t completion_value = 0;
};

} // namespace

struct MetalDevice {
    id<MTLDevice> device;
    std::shared_ptr<DispatchQueue> dispatch;
};

struct MetalKernel {
    std::shared_ptr<DispatchQueue> dispatch;
    id<MTLComputePipelineState> pipeline;
};

namespace {

constexpr u8_t UnspecifiedAccess = 1; // AccessType.NA on the Java side.
thread_local char last_error[2048];

// Keep Metal ownership outside the HAT footer, which is shared by all backends.
std::mutex shared_buffers_lock;
std::unordered_map<const void *, id<MTLBuffer>> shared_buffers;

id<MTLBuffer> find_shared_buffer(const void *address, size_t bytes) {
    if (address == nullptr || bytes == 0) {
        return nil;
    }

    std::lock_guard lock(shared_buffers_lock);
    auto it = shared_buffers.find(address);
    return it != shared_buffers.end() && it->second.length == bytes ? it->second : nil;
}

void set_error(const char *operation, const char *detail) {
    std::snprintf(last_error, sizeof(last_error), "%s: %s", operation, detail);
}

void set_error(const char *operation, NSError *error) {
    const char *detail = error.localizedDescription.UTF8String;
    set_error(operation, detail == nullptr ? "no Metal diagnostic" : detail);
}

bool launch_sizes(const MetalKernel &kernel, const DispatchContext &context,
                  MTLSize &grid, MTLSize &group) {
    if (context.type != 0 || context.tlx != 0 || context.tly != 0 || context.tlz != 0 ||
        context.wsx != 0 || context.wsy != 0 || context.wsz != 0) {
        set_error("Metal dispatch", "tile and warp scheduling are unsupported");
        return false;
    }

    if (context.dimensions < 1 || context.dimensions > 3 ||
        context.gsx <= 0 ||
        (context.dimensions >= 2 && context.gsy <= 0) ||
        (context.dimensions == 3 && context.gsz <= 0)) {
        set_error("Metal dispatch", "invalid grid dimensions or size");
        return false;
    }

    grid = MTLSizeMake(context.gsx, context.dimensions >= 2 ? context.gsy : 1,
                      context.dimensions == 3 ? context.gsz : 1);
    NSUInteger max_threads = kernel.pipeline.maxTotalThreadsPerThreadgroup;
    MTLSize limit = kernel.pipeline.device.maxThreadsPerThreadgroup;
    if (context.lsx == 0 && context.lsy == 0 && context.lsz == 0) {
        group = MTLSizeMake(std::min({grid.width, limit.width, max_threads,
                                     kernel.pipeline.threadExecutionWidth}), 1, 1);
        return true;
    }

    if (context.lsx <= 0 ||
        (context.dimensions >= 2 && context.lsy <= 0) ||
        (context.dimensions == 3 && context.lsz <= 0)) {
        set_error("Metal dispatch", "invalid threadgroup size");
        return false;
    }

    group = MTLSizeMake(context.lsx, context.dimensions >= 2 ? context.lsy : 1,
                       context.dimensions == 3 ? context.lsz : 1);
    if (group.width > limit.width || group.height > limit.height || group.depth > limit.depth ||
        group.width > max_threads / group.height / group.depth) {
        set_error("Metal dispatch", "threadgroup exceeds the pipeline or device limit");
        return false;
    }
    return true;
}

size_t scalar_size(u8_t variant) {
    switch (variant) {
        case 'B':
        case 'Z':
            return sizeof(u8_t);
        case 'S':
        case 'C':
            return sizeof(u16_t);
        case 'I':
        case 'F':
            return sizeof(u32_t);
        case 'J':
            return sizeof(u64_t);
        default:
            return 0;
    }
}

struct StagedBuffer {
    void *host = nullptr;
    size_t size = 0;
    id<MTLBuffer> buffer = nil;
    bool direct = false;
    bool write_back = false;
};

id<MTLBuffer> reuse_staging(DispatchQueue *dispatch, id<MTLDevice> device,
                            size_t slot, const void *host, size_t size) {
    if (dispatch == nullptr || slot >= dispatch->staging.size() || size > MaxReusableBufferBytes) {
        return nil;
    }

    auto &buffer = dispatch->staging[slot];
    if (buffer == nil || buffer.length != size) {
        buffer = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    }
    if (buffer != nil) {
        // Refresh the cached allocation from the current host argument.
        std::memcpy(buffer.contents, host, size);
    }
    return buffer;
}

bool bind_buffer(id<MTLComputeCommandEncoder> encoder, id<MTLDevice> device,
                 const KernelArg &arg, StagedBuffer &entry, DispatchQueue *reusable,
                 size_t slot, bool &use_completion_event) {
    auto [host, length, access] = arg.value.buffer;
    if (host == nullptr || length <= long(sizeof(BufferState)) ||
        (access != UnspecifiedAccess && (access & ~RW_BYTE) != 0)) {
        set_error("Metal dispatch", "invalid host buffer or access flags");
        return false;
    }

    // HAT rounds up the schema size before appending the host metadata.
    size_t padded_size = size_t(length) - sizeof(BufferState);
    const auto *footer = static_cast<const char *>(host) + padded_size;
    BufferState state;
    std::memcpy(&state, footer, sizeof(state));
    if (!state.ok() || state.ptr != host || state.length <= 0 ||
        size_t(state.length) > padded_size ||
        padded_size % alignof(BufferState) != 0 ||
        padded_size - size_t(state.length) >= alignof(BufferState) ||
        state.state == BufferState::DEVICE_OWNED) {
        set_error("Metal dispatch", "invalid buffer state or host data is stale");
        return false;
    }

    size_t size = size_t(state.length);
    if (entry.host == nullptr) {
        if (size > device.maxBufferLength) {
            set_error("Metal dispatch", "buffer exceeds the device limit");
            return false;
        }
        id<MTLBuffer> shared = find_shared_buffer(host, size_t(length));
        if (shared != nil && shared.device == device) {
            entry.buffer = shared;
            entry.direct = true;
        } else {
            // Write-only arrays still need their header and untouched elements.
            entry.buffer = reuse_staging(reusable, device, slot, host, size);
            if (entry.buffer == nil) {
                use_completion_event = false;
                entry.buffer = [device newBufferWithBytes:host length:size
                                                   options:MTLResourceStorageModeShared];
            }
        }
        if (entry.buffer == nil) {
            set_error("Metal dispatch", "could not allocate a staging buffer");
            return false;
        }
        entry.host = host;
        entry.size = size;
    }
    if (entry.size != size) {
        set_error("Metal dispatch", "aliased arguments disagree on buffer size");
        return false;
    }
    entry.write_back |= !entry.direct && access != RO_BYTE;
    [encoder setBuffer:entry.buffer offset:0 atIndex:arg.idx - 1];
    return true;
}

template<class BindBuffer>
bool encode_dispatch(MetalKernel &kernel, const ArgArray_s *args, int repetitions,
                     id<MTLComputeCommandEncoder> encoder, BindBuffer bind) {
    if (args == nullptr || args->argc == 0 || args->argc > MaxBufferBindings + 1) {
        set_error("Metal dispatch", "invalid argument count");
        return false;
    }
    const KernelArg &header = args->argv[0];
    if (header.variant != '&' || header.value.buffer.memorySegment == nullptr ||
        header.value.buffer.sizeInBytes < long(sizeof(DispatchContext))) {
        set_error("Metal dispatch", "missing HAT dispatch context");
        return false;
    }

    DispatchContext context;
    std::memcpy(&context, header.value.buffer.memorySegment, sizeof(context));
    MTLSize grid;
    MTLSize group;
    if (!launch_sizes(kernel, context, grid, group)) {
        return false;
    }

    [encoder setComputePipelineState:kernel.pipeline];
    for (unsigned index = 1; index < args->argc; index++) {
        const KernelArg &arg = args->argv[index];
        if (arg.idx != index) {
            set_error("Metal dispatch", "argument index does not match its slot");
            return false;
        }
        if (arg.variant == '&') {
            if (!bind(arg)) {
                return false;
            }
        } else {
            size_t size = scalar_size(arg.variant);
            if (size == 0) {
                set_error("Metal dispatch", "unsupported scalar argument type");
                return false;
            }
            [encoder setBytes:&arg.value length:size atIndex:index - 1];
        }
    }

    for (int i = 0; i < repetitions; i++) {
        [encoder dispatchThreads:grid threadsPerThreadgroup:group];
    }
    return true;
}

bool submit_and_wait(id<MTLCommandBuffer> command, DispatchQueue *reusable) {
    uint64_t value = 0;
    if (@available(macOS 12.0, *)) {
        if (reusable != nullptr && reusable->completion != nil &&
            reusable->completion_value != std::numeric_limits<uint64_t>::max()) {
            value = ++reusable->completion_value;
            [command encodeSignalEvent:reusable->completion value:value];
        }
    }
    [command commit];

    bool signaled = false;
    if (@available(macOS 12.0, *)) {
        if (value != 0) {
            // The final GPU command signals after the encoder's writes are visible.
            signaled = [reusable->completion waitUntilSignaledValue:value
                                                          timeoutMS:CompletionWaitMilliseconds];
        }
    }
    if (!signaled) {
        // A failed command buffer can terminate before reaching the signal.
        [command waitUntilCompleted];
    }
    MTLCommandBufferStatus status = command.status;
    if (signaled ? status == MTLCommandBufferStatusError : status != MTLCommandBufferStatusCompleted) {
        set_error("Metal command buffer execution", command.error);
        return false;
    }
    return true;
}

void write_back(const StagedBuffer &entry) {
    if (entry.write_back) {
        std::memcpy(entry.host, entry.buffer.contents, entry.size);
    }
}

} // namespace

struct MetalBatch {
    std::shared_ptr<DispatchQueue> dispatch;
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> encoder;
    std::unordered_map<void *, StagedBuffer> buffers;
    bool use_completion_event = true;
    bool failed = false;
};

MetalDevice *hat_metal_create_device() {
    @autoreleasepool {
        last_error[0] = '\0';
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil || ![device supportsFamily:MTLGPUFamilyApple7]) {
            set_error("Metal device", "an Apple Silicon GPU is required");
            return nullptr;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            set_error("Metal device", "could not create a command queue");
            return nullptr;
        }

        std::shared_ptr<DispatchQueue> dispatch;
        try {
            dispatch = std::make_shared<DispatchQueue>();
        } catch (const std::bad_alloc &) {
            set_error("Metal device", "could not allocate dispatch resources");
            return nullptr;
        }
        dispatch->queue = queue;
        if (@available(macOS 12.0, *)) {
            dispatch->completion = [device newSharedEvent];
        }
        auto *result = new (std::nothrow) MetalDevice{device, std::move(dispatch)};
        if (result == nullptr) {
            set_error("Metal device", "could not allocate a device handle");
        }
        return result;
    }
}

void hat_metal_release_device(MetalDevice *device) {
    delete device;
}

void *hat_metal_allocate_shared_buffer(MetalDevice *device, size_t bytes, size_t alignment) {
    @autoreleasepool {
        if (device == nullptr || !device->device.hasUnifiedMemory || bytes == 0 ||
            bytes > device->device.maxBufferLength || alignment == 0 || (alignment & (alignment - 1)) != 0) {
            return nullptr;
        }

        auto buffer = [device->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        void *address = buffer.contents;
        if (address == nullptr || reinterpret_cast<uintptr_t>(address) % alignment != 0) {
            return nullptr;
        }

        // Match Arena allocation semantics, including zeroed padding and footer.
        std::memset(address, 0, bytes);
        try {
            std::lock_guard lock(shared_buffers_lock);
            return shared_buffers.emplace(address, buffer).second ? address : nullptr;
        } catch (const std::bad_alloc &) {
            return nullptr;
        }
    }
}

void hat_metal_release_shared_buffer(void *address) {
    @autoreleasepool {
        std::lock_guard lock(shared_buffers_lock);
        shared_buffers.erase(address);
    }
}

bool hat_metal_is_shared_buffer(const void *address, size_t bytes) {
    @autoreleasepool {
        return find_shared_buffer(address, bytes) != nil;
    }
}

MetalKernel *hat_metal_compile(MetalDevice *device, const char *source, const char *name) {
    @autoreleasepool {
        last_error[0] = '\0';
        if (device == nullptr || source == nullptr || name == nullptr ||
            source[0] == '\0' || name[0] == '\0') {
            set_error("Metal compilation", "a device, source, and entry point are required");
            return nullptr;
        }

        NSString *text = [NSString stringWithUTF8String:source];
        NSString *entry = [NSString stringWithUTF8String:name];
        if (text == nil || entry == nil) {
            set_error("Metal compilation", "source and entry point must be UTF-8");
            return nullptr;
        }

        NSError *error = nil;
        auto library = [device->device newLibraryWithSource:text options:nil error:&error];
        if (library == nil) {
            set_error("Metal compilation", error);
            return nullptr;
        }

        auto function = [library newFunctionWithName:entry];
        if (function == nil || function.functionType != MTLFunctionTypeKernel) {
            set_error("Metal kernel entry point was not found", name);
            return nullptr;
        }

        auto pipeline = [device->device newComputePipelineStateWithFunction:function error:&error];
        if (pipeline == nil) {
            set_error("Metal pipeline creation", error);
            return nullptr;
        }

        auto *result = new (std::nothrow) MetalKernel{device->dispatch, pipeline};
        if (result == nullptr) {
            set_error("Metal compilation", "could not allocate a kernel handle");
        }
        return result;
    }
}

void hat_metal_release_kernel(MetalKernel *kernel) {
    delete kernel;
}

bool hat_metal_dispatch(MetalKernel *kernel, const ArgArray_s *args) {
    return hat_metal_dispatch_repeated(kernel, args, 1);
}

bool hat_metal_dispatch_repeated(MetalKernel *kernel, const ArgArray_s *args, int repetitions) {
    @autoreleasepool {
        last_error[0] = '\0';
        if (repetitions <= 0) {
            set_error("Metal dispatch", "repeat count must be positive");
            return false;
        }
        if (kernel == nullptr) {
            set_error("Metal dispatch", "missing kernel");
            return false;
        }

        auto &dispatch = *kernel->dispatch;
        // Concurrent callers can submit with their own staging instead of blocking on the cache.
        std::unique_lock lock(dispatch.staging_lock, std::try_to_lock);
        auto *reusable = lock.owns_lock() ? &dispatch : nullptr;
        bool use_completion_event = reusable != nullptr;

        id<MTLCommandBuffer> command = [dispatch.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        if (encoder == nil) {
            set_error("Metal dispatch", "could not create a compute command encoder");
            return false;
        }
        std::array<StagedBuffer, MaxBufferBindings> staged{};
        bool encoded = encode_dispatch(*kernel, args, repetitions, encoder, [&](const KernelArg &arg) {
            auto slot = std::find_if(staged.begin(), staged.end(), [&](const StagedBuffer &entry) {
                return entry.host == nullptr || entry.host == arg.value.buffer.memorySegment;
            });
            return bind_buffer(encoder, kernel->pipeline.device, arg, *slot, reusable,
                               slot - staged.begin(), use_completion_event);
        });
        [encoder endEncoding];
        if (!encoded) {
            return false;
        }
        if (!submit_and_wait(command, use_completion_event ? reusable : nullptr)) {
            return false;
        }

        for (const auto &entry : staged) {
            write_back(entry);
        }
        return true;
    }
}

MetalBatch *hat_metal_begin_batch(MetalDevice *device) {
    @autoreleasepool {
        last_error[0] = '\0';
        if (device == nullptr) {
            set_error("Metal batch", "missing device");
            return nullptr;
        }
        id<MTLCommandBuffer> command = [device->dispatch->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        if (encoder == nil) {
            set_error("Metal batch", "could not create a compute command encoder");
            return nullptr;
        }
        auto *batch = new (std::nothrow) MetalBatch{device->dispatch, command, encoder, {}};
        if (batch == nullptr) {
            [encoder endEncoding];
            set_error("Metal batch", "could not allocate batch state");
        }
        return batch;
    }
}

bool hat_metal_append_batch(MetalBatch *batch, MetalKernel *kernel, const ArgArray_s *args) {
    @autoreleasepool {
        last_error[0] = '\0';
        if (batch == nullptr || batch->encoder == nil || batch->failed) {
            set_error("Metal batch", "batch is unavailable");
            return false;
        }
        if (kernel == nullptr || kernel->dispatch != batch->dispatch) {
            set_error("Metal batch", "kernel belongs to a different queue or is missing");
            batch->failed = true;
            return false;
        }
        try {
            batch->failed = !encode_dispatch(*kernel, args, 1, batch->encoder, [&](const KernelArg &arg) {
                // A staged allocation remains bound to its host address for the entire batch.
                auto &entry = batch->buffers[arg.value.buffer.memorySegment];
                return bind_buffer(batch->encoder, kernel->pipeline.device, arg, entry, nullptr, 0,
                                   batch->use_completion_event);
            });
        } catch (const std::bad_alloc &) {
            set_error("Metal batch", "could not retain batch buffers");
            batch->failed = true;
        }
        return !batch->failed;
    }
}

bool hat_metal_submit_batch(MetalBatch *batch) {
    @autoreleasepool {
        last_error[0] = '\0';
        if (batch == nullptr || batch->encoder == nil || batch->failed) {
            set_error("Metal batch", "batch is unavailable");
            return false;
        }
        [batch->encoder endEncoding];
        batch->encoder = nil;
        auto &dispatch = *batch->dispatch;
        std::unique_lock lock(dispatch.staging_lock, std::try_to_lock);
        auto *completion = lock.owns_lock() && batch->use_completion_event ? &dispatch : nullptr;
        if (!submit_and_wait(batch->command, completion)) {
            return false;
        }
        for (const auto &binding : batch->buffers) {
            write_back(binding.second);
        }
        return true;
    }
}

void hat_metal_release_batch(MetalBatch *batch) {
    @autoreleasepool {
        if (batch != nullptr) {
            [batch->encoder endEncoding];
            delete batch;
        }
    }
}

const char *hat_metal_last_error() {
    return last_error;
}
