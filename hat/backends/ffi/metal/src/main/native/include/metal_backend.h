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

#ifndef HAT_METAL_BACKEND_H
#define HAT_METAL_BACKEND_H

#include <cstddef>

struct ArgArray_s;
struct MetalDevice;
struct MetalKernel;
struct MetalBatch;

extern "C" {

MetalDevice *hat_metal_create_device();
void hat_metal_release_device(MetalDevice *device);

// Allocates CPU-visible Metal storage. The caller owns it until release.
void *hat_metal_allocate_shared_buffer(MetalDevice *device, std::size_t bytes, std::size_t alignment);
void hat_metal_release_shared_buffer(void *address);
bool hat_metal_is_shared_buffer(const void *address, std::size_t bytes);

// The returned kernel retains the Metal device and command queue.
MetalKernel *hat_metal_compile(MetalDevice *device, const char *source, const char *name);
void hat_metal_release_kernel(MetalKernel *kernel);

// Dispatches synchronously using the shared HAT argument and buffer layouts.
bool hat_metal_dispatch(MetalKernel *kernel, const ArgArray_s *args);

// Reuses the same bindings in a serial command buffer and waits for the entire batch.
bool hat_metal_dispatch_repeated(MetalKernel *kernel, const ArgArray_s *args, int repetitions);

// Appends launches with their own bindings to one serial command buffer.
MetalBatch *hat_metal_begin_batch(MetalDevice *device);
bool hat_metal_append_batch(MetalBatch *batch, MetalKernel *kernel, const ArgArray_s *args);
bool hat_metal_submit_batch(MetalBatch *batch);
void hat_metal_release_batch(MetalBatch *batch);

// The returned diagnostic is valid until the next operation on the calling thread.
const char *hat_metal_last_error();

}

#endif
