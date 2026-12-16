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

import hat.Accelerator;
import hat.Accelerator.Compute;
import hat.ComputeContext;
import hat.NDRange;
import hat.buffer.ArgArray;
import hat.buffer.DispatchContext;
import hat.buffer.F32Array;
import jdk.incubator.code.Reflect;
import optkl.ifacemapper.BufferState;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandles;

import static hat.KernelContext.GIX;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static optkl.ifacemapper.MappableIface.getMemorySegment;

/** Runs with native access enabled and a Metal-capable GPU. */
public class MetalBufferChecks {
    private static final String PROPERTY = "hat.metal.zeroCopy";

    public static void main(String[] args) {
        checkAllocationLifetime();
        String previous = System.getProperty(PROPERTY);
        try {
            System.setProperty(PROPERTY, "true");
            var direct = new Accelerator(MethodHandles.lookup(), new MetalBackend());
            System.setProperty(PROPERTY, "false");
            var staged = new Accelerator(MethodHandles.lookup(), new MetalBackend());

            var input = F32Array.create(direct, 64);
            var output = F32Array.create(direct, 65);
            var foreign = F32Array.create(staged, 65);
            var large = F32Array.create(direct, 256 * 1024);
            check(MetalRuntime.isSharedBuffer(getMemorySegment(input)), "Small input is not shared");
            check(MetalRuntime.isSharedBuffer(getMemorySegment(output)), "Small output is not shared");
            check(BufferState.of(input).getVendorPtr().equals(MemorySegment.NULL),
                    "Shared allocation tagged another backend's footer slot");
            check(!MetalRuntime.isSharedBuffer(getMemorySegment(foreign)), "The opt-out still allocated shared memory");
            check(!MetalRuntime.isSharedBuffer(getMemorySegment(large)), "Large array bypassed staging");
            check(!MetalRuntime.isSharedBuffer(direct.allocateBuffer(ArgArray.class, 128, 8)),
                    "CPU-only argument storage is shared");
            check(!MetalRuntime.isSharedBuffer(direct.allocateBuffer(DispatchContext.class, 128, 8)),
                    "CPU-only dispatch storage is shared");

            checkDispatch(direct, input, output, 3);
            checkDispatch(direct, input, output, 7);
            checkDispatch(direct, input, foreign, 9);
            checkDispatch(direct, foreign, output, 11);
        } finally {
            if (previous == null) {
                System.clearProperty(PROPERTY);
            } else {
                System.setProperty(PROPERTY, previous);
            }
        }
        IO.println("Metal shared allocation, lifetime, direct dispatch and staging checks passed");
    }

    private static void checkAllocationLifetime() {
        long address;
        try (Arena lifetime = Arena.ofConfined()) {
            var runtime = new MetalRuntime(lifetime);
            try (Arena owner = Arena.ofConfined()) {
                var storage = runtime.allocateSharedBuffer(4096, 16, owner);
                check(storage.byteSize() == 4096 && storage.address() % 16 == 0,
                        "Shared storage has the wrong size or alignment");
                check(MetalRuntime.isSharedBuffer(storage), "Shared storage was not registered");
                check(storage.get(JAVA_INT, 0) == 0 && storage.get(JAVA_INT, 4092) == 0,
                        "Shared storage was not initialized to zero");
                check(runtime.allocateSharedBuffer(0, 16, owner).equals(MemorySegment.NULL),
                        "An empty shared allocation was accepted");
                address = storage.address();
            }
            // Query the registry by address without reading the released storage.
            check(!MetalRuntime.isSharedBuffer(MemorySegment.ofAddress(address).reinterpret(4096)),
                    "Closing the buffer owner left its allocation registered");
        }
    }

    @Reflect
    private static void transform(F32Array input, F32Array output) {
        int i = GIX();
        output.array(i, input.array(i) * 2.0f + 1.0f);
    }

    @Reflect
    private static void run(ComputeContext cc, F32Array input, F32Array output) {
        cc.dispatchKernel(NDRange.of1D(64, 16), () -> transform(input, output));
    }

    @Reflect
    private static void checkDispatch(Accelerator accelerator, F32Array input, F32Array output, int offset) {
        Compute compute = (@Reflect Compute) cc -> run(cc, input, output);
        for (int i = 0; i < 64; i++) {
            input.array(i, i - offset);
            output.array(i, Float.NaN);
        }
        output.array(64, 99.0f);
        accelerator.compute(compute);
        for (int i = 0; i < 64; i++) {
            check(output.array(i) == (i - offset) * 2.0f + 1.0f, "Wrong output at " + i);
        }
        check(output.array(64) == 99.0f, "Dispatch overwrote the untouched tail");
    }

    private static void check(boolean passed, String message) {
        if (!passed) {
            throw new AssertionError(message);
        }
    }
}
