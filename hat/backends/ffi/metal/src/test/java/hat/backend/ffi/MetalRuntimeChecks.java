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
import java.lang.foreign.MemorySegment;

/** Runs with native access enabled and a Metal-capable GPU. */
public class MetalRuntimeChecks {
    private static final String SOURCE = """
            #include <metal_stdlib>
            kernel void copy(device int *value [[buffer(0)]]) {
                *value = 7;
            }
            """;

    public static void main(String[] args) {
        MemorySegment kernel;
        try (Arena lifetime = Arena.ofConfined()) {
            var runtime = new MetalRuntime(lifetime);
            expectFailure(() -> runtime.compile("invalid shader", "copy"), "Metal compilation");
            expectFailure(() -> runtime.compile(SOURCE, "missing"), "missing");
            kernel = runtime.compile(SOURCE, "copy");
            if (!kernel.scope().isAlive()) {
                throw new AssertionError("The kernel handle closed before the runtime arena");
            }
            expectFailure(() -> runtime.dispatch(kernel, MemorySegment.NULL, 1), "Metal dispatch");
            expectFailure(() -> runtime.dispatch(kernel, MemorySegment.NULL, 0), "repeat count must be positive");
        }
        if (kernel.scope().isAlive()) {
            throw new AssertionError("Closing the runtime arena left the kernel handle accessible");
        }
        IO.println("Metal runtime lifetime and diagnostic tests passed");
    }

    private static void expectFailure(Runnable action, String diagnostic) {
        try {
            action.run();
            throw new AssertionError("Expected Metal failure containing " + diagnostic);
        } catch (IllegalStateException expected) {
            if (!expected.getMessage().contains(diagnostic)) {
                throw new AssertionError("Unexpected Metal diagnostic", expected);
            }
        }
    }
}
