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
import hat.buffer.BF16Array;
import hat.buffer.F16Array;
import hat.buffer.F32Array;
import hat.buffer.S32Array;
import hat.callgraph.KernelCallGraph;
import hat.codetypes.TileType;
import hat.dialect.TileOps;
import hat.types.BF16;
import hat.types.Tensor;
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

    @Reflect
    private static void bfloatOperators(BF16Array input, BF16Array output, float operand) {
        BF16 a = input.array(0);
        BF16 b = input.array(1);
        output.array(0).value(BF16.add(a, b).value());
        output.array(1).value(BF16.sub(a, b).value());
        output.array(2).value(BF16.mul(a, b).value());
        output.array(3).value(BF16.div(a, b).value());
        output.array(4).value(BF16.add(a, operand).value());
    }

    @Reflect
    private static void computeBFloatOperators(ComputeContext cc, BF16Array input, BF16Array output, float operand) {
        cc.dispatchKernel(NDRange.of1D(1), () -> bfloatOperators(input, output, operand));
    }

    @Reflect
    private static void tensorTileOffsets(F16Array input, F32Array output) {
        int origin = GIX();
        var shape = Tensor.shape(8, 8, 8);
        Tensor a = Tensor.loadF16(input, origin + 8, 2, 24, shape, Tensor.ofColumnMajor());
        Tensor b = Tensor.loadF16(input, 3, origin + 4, 24, shape);
        Tensor result = Tensor.zeros(shape, float.class);
        result = Tensor.mma(a, b, result);
        Tensor.store(output, 2, origin + 3, result, 24, Tensor.ofColumnMajor());
    }

    @Reflect
    private static void computeTensorTileOffsets(ComputeContext cc, F16Array input, F32Array output) {
        cc.dispatchKernel(NDRange.of2D(32, 1, 32, 1), () -> tensorTileOffsets(input, output));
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

            var input = BF16Array.create(accelerator, 2);
            var result = BF16Array.create(accelerator, 5);
            float operand = 0.5f;
            accelerator.compute((@Reflect Compute) cc -> computeBFloatOperators(cc, input, result, operand));
            String source = new MetalHATKernelBuilder(backend.graph)
                    .build(backend.config(), new Object[]{input, result, operand});
            String kernel = source.substring(source.indexOf("HAT_KERNEL void bfloatOperators("));
            for (String operator : List.of("+", "-", "*")) {
                if (!kernel.contains("HAT_BF16_BINARY(a, " + operator + ", b)")) {
                    throw new AssertionError("Expected native BF16 lowering for " + operator);
                }
            }
            if (!kernel.contains("BF16_OF(hat_bf16_float(a) / hat_bf16_float(b))")
                    || !kernel.contains("BF16_OF(hat_bf16_float(a) + hat_bf16_float(operand))")) {
                throw new AssertionError("Expected FP32 lowering for division and mixed BF16/FP32 operators");
            }

            var tensorInput = F16Array.create(accelerator, 24 * 24);
            var tensorOutput = F32Array.create(accelerator, 24 * 24);
            accelerator.compute((@Reflect Compute) cc ->
                    computeTensorTileOffsets(cc, tensorInput, tensorOutput));
            String tensorSource = new MetalHATKernelBuilder(backend.graph)
                    .build(backend.config(), new Object[]{tensorInput, tensorOutput});
            int helperStart = tensorSource.indexOf("inline device T *hat_matrix_tile");
            if (helperStart < 0) {
                throw new AssertionError("Missing Metal tensor address helper");
            }
            String helper = tensorSource.substring(helperStart, tensorSource.indexOf('}', helperStart));
            if (helper.contains("ulong")
                    || !helper.contains("column * leading + row")
                    || !helper.contains("row * leading + column")) {
                throw new AssertionError("Expected 32-bit element offsets for both tensor layouts");
            }
            if (!tensorSource.contains(", origin, 2, 24, true, 8)")
                    || !tensorSource.contains(", 3, origin, 24, false, 4)")
                    || !tensorSource.contains(", 2, origin+3, 24, true)")) {
                throw new AssertionError("Expected only the contiguous-axis increments to be emitted separately");
            }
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
