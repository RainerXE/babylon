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

import hat.ComputeContext;
import hat.Config;
import hat.NDRange;
import hat.annotations.Kernel;
import hat.annotations.Preformatted;
import hat.annotations.TypeDef;
import hat.backend.Backend;
import hat.buffer.ArgArray;
import hat.buffer.DispatchContext;
import hat.callgraph.KernelCallGraph;
import jdk.incubator.code.dialect.java.JavaType;
import optkl.ifacemapper.MappableIface;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Reference;
import java.lang.invoke.MethodHandles;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Executes reflected HAT kernels using the synchronous macOS Metal runtime. */
public final class MetalBackend extends Backend {
    private record CompiledKernel(MemorySegment kernel, ArgArray arguments) {}

    private static final int SIMD_GROUP_WIDTH = 32; // Apple silicon compute SIMD groups.
    private static final int SIMD_MATRIX_SIZE = 8;
    private static final long DEFAULT_SHARED_BUFFER_LIMIT = 32L * 1024 * 1024;

    private final Map<KernelCallGraph, CompiledKernel> kernels = new HashMap<>();
    private final long sharedBufferLimit = Boolean.parseBoolean(System.getProperty("hat.metal.zeroCopy", "true"))
            ? Long.getLong("hat.metal.zeroCopyMaxBytes", DEFAULT_SHARED_BUFFER_LIMIT)
            : 0L;
    private MetalRuntime runtime;

    public MetalBackend() {
        super(Arena.ofAuto(), MethodHandles.lookup(), Config.fromEnvOrProperty());
    }

    @Override
    public MemorySegment allocateBuffer(Class<?> bufferType, long byteSize, long byteAlignment) {
        // These control records are consumed by the CPU, not bound as shader buffers.
        if (byteSize > 0 && byteSize <= sharedBufferLimit
                && bufferType != ArgArray.class && bufferType != DispatchContext.class) {
            var shared = runtime().allocateSharedBuffer(byteSize, byteAlignment, Arena.ofAuto());
            if (!shared.equals(MemorySegment.NULL)) {
                return shared;
            }
        }
        return super.allocateBuffer(bufferType, byteSize, byteAlignment);
    }

    private synchronized MetalRuntime runtime() {
        if (runtime == null) {
            runtime = new MetalRuntime(arena());
        }
        return runtime;
    }

    @Override
    public void computeContextHandoff(ComputeContext computeContext) {
        // The native runtime keeps host buffers current after every dispatch.
    }

    @Override
    public void dispatchCompute(ComputeContext computeContext, Object[] args) {
        computeContext.invokeWithArgs(args);
    }

    @Override
    public void dispatchKernel(KernelCallGraph graph, NDRange range, Object[] args) {
        dispatchKernelRepeated(graph, range, args, 1);
    }

    @Override
    public synchronized void dispatchKernelRepeated(KernelCallGraph graph, NDRange range, Object[] args,
                                                     int repetitions) {
        var compiled = prepare(graph, range, args);
        try {
            runtime.dispatch(compiled.kernel(), MappableIface.getMemorySegment(compiled.arguments()), repetitions);
        } finally {
            // The native argument array contains addresses, not references to their owners.
            Reference.reachabilityFence(args);
        }
    }

    @Override
    public synchronized void dispatchKernelBatch(List<KernelLaunch> launches) {
        if (launches.isEmpty()) {
            return;
        }
        try (var lifetime = Arena.ofConfined()) {
            var batch = runtime().beginBatch(lifetime);
            for (var launch : launches) {
                var compiled = prepare(launch.graph(), launch.range(), launch.arguments());
                // Encoding consumes the current argument bindings before the next update.
                runtime.appendBatch(batch, compiled.kernel(), MappableIface.getMemorySegment(compiled.arguments()));
            }
            runtime.submitBatch(batch);
        } finally {
            Reference.reachabilityFence(launches);
        }
    }

    private CompiledKernel prepare(KernelCallGraph graph, NDRange range, Object[] args) {
        if (graph.useTensors()) {
            range = simdGroupRange(range);
        } else if (range.hasTile() || range.hasWarp()) {
            throw new UnsupportedOperationException("Metal does not support tile or warp scheduling");
        }

        var context = (DispatchContext) args[0];
        DispatchContext.setGrid(context, range);

        var compiled = kernels.computeIfAbsent(graph, g -> compile(g, args));
        ArgArray.update(compiled.arguments(), graph, args);
        return compiled;
    }

    private static NDRange simdGroupRange(NDRange range) {
        if (!(range instanceof NDRange.NDRange2D.Impl(var global, var local, var tile, var warp))
                || !warp.x() || warp.y() || tile.x() <= 0 || tile.y() <= 0
                || tile.x() % SIMD_MATRIX_SIZE != 0 || tile.y() % SIMD_MATRIX_SIZE != 0) {
            throw new UnsupportedOperationException("Metal tensor dispatch requires tile sizes divisible by 8 and a 2D warp in X");
        }

        int x = global.x();
        int y = global.y();
        int localX = local.x();
        int localY = local.y();
        if (x <= 0 || y <= 0 || x % tile.x() != 0 || y % tile.y() != 0) {
            throw new IllegalArgumentException("Metal tensor grid sizes must be positive multiples of the tile sizes");
        }
        if (localX <= 0 || localX % SIMD_GROUP_WIDTH != 0 || localY <= 0) {
            throw new IllegalArgumentException("Metal tensor threadgroups require complete SIMD groups along X");
        }

        int threadsX = Math.multiplyExact(x / tile.x(), SIMD_GROUP_WIDTH);
        return NDRange.of2D(threadsX, y / tile.y(), localX, localY);
    }

    private CompiledKernel compile(KernelCallGraph graph, Object[] args) {
        var entryPoint = graph.callDag.entryPoint.method();
        if (entryPoint.isAnnotationPresent(Kernel.class) ||
                entryPoint.isAnnotationPresent(Preformatted.class) ||
                entryPoint.isAnnotationPresent(TypeDef.class)) {
            throw new UnsupportedOperationException("Metal requires a reflected Java kernel");
        }
        if (graph.accessedTypes.contains(JavaType.DOUBLE)) {
            throw new UnsupportedOperationException("Metal does not support double-precision Java kernels");
        }
        if (graph.isUsesAtomics()) {
            throw new UnsupportedOperationException("Metal does not support HAT atomic operations");
        }

        var builder = new MetalHATKernelBuilder(graph);
        String source = builder.build(config(), Arrays.copyOfRange(args, 1, args.length));
        if (config().showCode()) {
            IO.println(source);
        }
        var arguments = ArgArray.create(graph.computeCallGraph.computeContext.accelerator(), graph, args);
        return new CompiledKernel(runtime().compile(source, entryPoint.getName()), arguments);
    }

    @Override
    public void dispatchTile(KernelCallGraph graph, NDRange range, Object... args) {
        throw new UnsupportedOperationException("Metal does not support HAT tile kernels");
    }
}
