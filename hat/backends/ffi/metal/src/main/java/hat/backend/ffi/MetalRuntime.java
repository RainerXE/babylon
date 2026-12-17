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
package hat.backend.ffi;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BOOLEAN;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

final class MetalRuntime {
    private static final Linker LINKER = Linker.nativeLinker();
    private static final SymbolLookup SYMBOLS;

    static {
        System.loadLibrary("metal_backend");
        SYMBOLS = SymbolLookup.loaderLookup();
    }

    private static final MethodHandle CREATE_DEVICE = bind("create_device", FunctionDescriptor.of(ADDRESS));
    private static final MethodHandle RELEASE_DEVICE = bind("release_device", FunctionDescriptor.ofVoid(ADDRESS));
    private static final MethodHandle ALLOCATE_SHARED_BUFFER = bind("allocate_shared_buffer",
            FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_LONG, JAVA_LONG));
    private static final MethodHandle RELEASE_SHARED_BUFFER = bind("release_shared_buffer",
            FunctionDescriptor.ofVoid(ADDRESS));
    private static final MethodHandle IS_SHARED_BUFFER = bind("is_shared_buffer",
            FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS, JAVA_LONG));
    private static final MethodHandle COMPILE = bind("compile", FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, ADDRESS));
    private static final MethodHandle RELEASE_KERNEL = bind("release_kernel", FunctionDescriptor.ofVoid(ADDRESS));
    private static final MethodHandle DISPATCH = bind("dispatch_repeated",
            FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS, ADDRESS, JAVA_INT));
    private static final MethodHandle BEGIN_BATCH = bind("begin_batch", FunctionDescriptor.of(ADDRESS, ADDRESS));
    private static final MethodHandle APPEND_BATCH = bind("append_batch",
            FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS, ADDRESS, ADDRESS));
    private static final MethodHandle SUBMIT_BATCH = bind("submit_batch", FunctionDescriptor.of(JAVA_BOOLEAN, ADDRESS));
    private static final MethodHandle RELEASE_BATCH = bind("release_batch", FunctionDescriptor.ofVoid(ADDRESS));
    private static final MethodHandle LAST_ERROR = bind("last_error", FunctionDescriptor.of(ADDRESS));

    private final Arena lifetime;
    private final MemorySegment device;

    MetalRuntime(Arena lifetime) {
        this.lifetime = lifetime;
        try {
            device = retain((MemorySegment) CREATE_DEVICE.invokeExact(), RELEASE_DEVICE);
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable e) {
            throw new IllegalStateException("Metal device creation failed", e);
        }
    }

    private static MethodHandle bind(String name, FunctionDescriptor descriptor) {
        return LINKER.downcallHandle(SYMBOLS.findOrThrow("hat_metal_" + name), descriptor);
    }

    private MemorySegment retain(MemorySegment handle, MethodHandle release) throws Throwable {
        if (handle.equals(MemorySegment.NULL)) {
            throw failure();
        }
        return adopt(handle, 0, lifetime, release);
    }

    private static MemorySegment adopt(MemorySegment handle, long bytes, Arena owner, MethodHandle release) throws Throwable {
        try {
            return handle.reinterpret(bytes, owner, segment -> {
                try {
                    release.invokeExact(segment);
                } catch (Throwable e) {
                    throw new IllegalStateException("Metal handle release failed", e);
                }
            });
        } catch (RuntimeException | Error e) {
            release.invokeExact(handle);
            throw e;
        }
    }

    MemorySegment allocateSharedBuffer(long bytes, long alignment, Arena owner) {
        try {
            MemorySegment address = (MemorySegment) ALLOCATE_SHARED_BUFFER.invokeExact(device, bytes, alignment);
            return address.equals(MemorySegment.NULL) ? address : adopt(address, bytes, owner, RELEASE_SHARED_BUFFER);
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable e) {
            throw new IllegalStateException("Metal shared buffer allocation failed", e);
        }
    }

    static boolean isSharedBuffer(MemorySegment segment) {
        try {
            return (boolean) IS_SHARED_BUFFER.invokeExact(segment, segment.byteSize());
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable e) {
            throw new IllegalStateException("Metal shared buffer lookup failed", e);
        }
    }

    MemorySegment compile(String source, String entryPoint) {
        try (Arena strings = Arena.ofConfined()) {
            MemorySegment kernel = (MemorySegment) COMPILE.invokeExact(
                    device, strings.allocateFrom(source), strings.allocateFrom(entryPoint));
            return retain(kernel, RELEASE_KERNEL);
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable e) {
            throw new IllegalStateException("Metal kernel compilation failed", e);
        }
    }

    void dispatch(MemorySegment kernel, MemorySegment arguments, int repetitions) {
        try {
            if (!(boolean) DISPATCH.invokeExact(kernel, arguments, repetitions)) {
                throw failure();
            }
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable e) {
            throw new IllegalStateException("Metal kernel dispatch failed", e);
        }
    }

    MemorySegment beginBatch(Arena owner) {
        try {
            var handle = (MemorySegment) BEGIN_BATCH.invokeExact(device);
            if (handle.equals(MemorySegment.NULL)) {
                throw failure();
            }
            return adopt(handle, 0, owner, RELEASE_BATCH);
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable e) {
            throw new IllegalStateException("Metal batch creation failed", e);
        }
    }

    void appendBatch(MemorySegment batch, MemorySegment kernel, MemorySegment arguments) {
        try {
            if (!(boolean) APPEND_BATCH.invokeExact(batch, kernel, arguments)) {
                throw failure();
            }
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable e) {
            throw new IllegalStateException("Metal batch encoding failed", e);
        }
    }

    void submitBatch(MemorySegment batch) {
        try {
            if (!(boolean) SUBMIT_BATCH.invokeExact(batch)) {
                throw failure();
            }
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable e) {
            throw new IllegalStateException("Metal batch submission failed", e);
        }
    }

    private static IllegalStateException failure() throws Throwable {
        MemorySegment error = (MemorySegment) LAST_ERROR.invokeExact();
        // The native diagnostic is NUL-terminated and lives in a 2048-byte thread-local buffer.
        return new IllegalStateException(error.reinterpret(2048).getString(0));
    }
}
