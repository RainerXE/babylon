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
import hat.Config;
import hat.NDRange;
import hat.backend.Backend;
import hat.buffer.S32Array;
import hat.callgraph.KernelCallGraph;
import hat.codetypes.TileType;
import hat.dialect.TileOps;
import jdk.incubator.code.Reflect;
import jdk.incubator.code.dialect.core.CoreOp;
import jdk.incubator.code.dialect.java.JavaType;
import optkl.OpHelper.Invoke;

import java.lang.foreign.Arena;
import java.lang.invoke.MethodHandles;
import java.util.List;

import static hat.KernelContext.GIX;

public class MetalCodegenChecks {
    @Reflect
    private static void writeIndex(S32Array output) {
        int index = GIX();
        output.array(index, index);
    }

    @Reflect
    private static void compute(ComputeContext cc, S32Array output) {
        cc.dispatchKernel(NDRange.of1D(1), () -> writeIndex(output));
    }

    private static final class RecordingBackend extends Backend {
        private KernelCallGraph graph;

        RecordingBackend(Arena arena) {
            super(arena, MethodHandles.lookup(), Config.fromEnvOrProperty());
        }

        @Override
        public void computeContextHandoff(ComputeContext context) {
        }

        @Override
        public void dispatchCompute(ComputeContext context, Object[] args) {
            context.invokeWithArgs(args);
        }

        @Override
        public void dispatchKernel(KernelCallGraph graph, NDRange range, Object[] args) {
            this.graph = graph;
        }

        @Override
        public void dispatchTile(KernelCallGraph graph, NDRange range, Object... args) {
            throw new AssertionError("Expected the scalar dispatch path");
        }
    }

    public static void main(String[] args) {
        try (Arena arena = Arena.ofConfined()) {
            var backend = new RecordingBackend(arena);
            var accelerator = new Accelerator(MethodHandles.lookup(), backend);
            var output = S32Array.create(accelerator, 1);
            accelerator.compute((@Reflect Compute) cc -> compute(cc, output));

            var graph = backend.graph;
            var function = graph.callDag.entryPoint.funcOp();
            var variable = function.elements()
                    .filter(CoreOp.VarOp.class::isInstance)
                    .map(CoreOp.VarOp.class::cast)
                    .filter(op -> op.varName().equals("index"))
                    .findFirst().orElseThrow();
            var invoke = Invoke.stream(graph.lookup(), function).findFirst().orElseThrow();
            var builder = new MetalHATKernelBuilder(graph);

            expectUnsupported(() -> builder.atomicInc(variable.result(), "atomicInc"), "atomics");
            expectUnsupported(() -> builder.varOpTile(variable), "tiles");
            expectUnsupported(() -> builder.tileDeviceKernelDeclaration(
                    new TileType(JavaType.FLOAT, List.of(4, 4))), "tiles");
            expectUnsupported(() -> builder.hatTileAlignOperation(invoke), "tiles");
            expectUnsupported(() -> builder.hatTensorCreateOperation(invoke), "tensors");
            expectUnsupported(() -> builder.hatTensorLoad(invoke), "tensors");
            expectUnsupported(() -> builder.hatTensorStore(invoke), "tensors");
            expectUnsupported(() -> builder.recurse(new TileOps.TilePidOp(0) {}), "Tile operation");
            expectUnsupported(() -> builder.mapMathIntrinsic("unsupported_intrinsic"), "math operation");

            checkMapping(builder, "min", "min");
            checkMapping(builder, "minf", "fmin");
            checkMapping(builder, "minf16", "fmin");
            checkMapping(builder, "maxf16", "fmax");
            checkMapping(builder, "expf", "exp");
            checkMapping(builder, "expf16", "exp");
            checkMapping(builder, "native_exp", "exp");
            checkMapping(builder, "native_cosf", "cos");
            checkMapping(builder, "native_sinf", "sin");
            checkMapping(builder, "native_tanf", "tan");
        }
        IO.println("Metal code generation capability checks passed");
    }

    private static void checkMapping(MetalHATKernelBuilder builder, String hatName, String metalName) {
        if (!builder.mapMathIntrinsic(hatName).equals(metalName)) {
            throw new AssertionError("Incorrect Metal intrinsic for " + hatName);
        }
    }

    private static void expectUnsupported(Runnable action, String feature) {
        try {
            action.run();
            throw new AssertionError("Expected Metal to reject " + feature);
        } catch (UnsupportedOperationException expected) {
            if (!expected.getMessage().contains(feature)) {
                throw new AssertionError("Unexpected Metal diagnostic", expected);
            }
        }
    }
}
