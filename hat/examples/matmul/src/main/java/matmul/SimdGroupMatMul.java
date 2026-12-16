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
package matmul;

import hat.Accelerator;
import hat.Accelerator.Compute;
import hat.ComputeContext;
import hat.NDRange;
import hat.backend.Backend;
import hat.buffer.BF16Array;
import hat.buffer.F16Array;
import hat.buffer.F32Array;
import hat.examples.common.ParseArgs;
import hat.types.BF16;
import hat.types.F16;
import hat.types.Tensor;
import jdk.incubator.code.Reflect;

import java.lang.invoke.MethodHandles;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static hat.KernelContext.GIX;
import static hat.KernelContext.GIY;
import static hat.KernelContext.WRS;
import static hat.examples.common.StatUtils.dumpStatsToCSVFile;

final class SimdGroupMatMul {
    private static final int TILE_SIZE = 8;

    private SimdGroupMatMul() {
    }

    @Reflect
    private static void multiplyHalf(F16Array left, F16Array right, F32Array output, int size) {
        int row = GIY() * TILE_SIZE;
        int column = GIX() / WRS() * TILE_SIZE;
        var shape = Tensor.shape(TILE_SIZE, TILE_SIZE, TILE_SIZE);
        Tensor accumulator = Tensor.zeros(shape, float.class);

        for (int k = 0; k < size; k += TILE_SIZE) {
            Tensor a = Tensor.loadF16(left, row, k, size, shape);
            Tensor b = Tensor.loadF16(right, k, column, size, shape);
            accumulator = Tensor.mma(a, b, accumulator);
        }
        Tensor.store(output, row, column, accumulator, size);
    }

    @Reflect
    private static void multiplyBFloat(BF16Array left, BF16Array right, F32Array output, int size) {
        int row = GIY() * TILE_SIZE;
        int column = GIX() / WRS() * TILE_SIZE;
        var shape = Tensor.shape(TILE_SIZE, TILE_SIZE, TILE_SIZE);
        Tensor accumulator = Tensor.zeros(shape, float.class);

        for (int k = 0; k < size; k += TILE_SIZE) {
            Tensor a = Tensor.loadBF16(left, row, k, size, shape);
            Tensor b = Tensor.loadBF16(right, k, column, size, shape);
            accumulator = Tensor.mma(a, b, accumulator);
        }
        Tensor.store(output, row, column, accumulator, size);
    }

    @Reflect
    private static void dispatchHalf(ComputeContext cc, F16Array left, F16Array right, F32Array output,
                                     int size, NDRange range) {
        cc.dispatchKernel(range, () -> multiplyHalf(left, right, output, size));
    }

    @Reflect
    private static void dispatchBFloat(ComputeContext cc, BF16Array left, BF16Array right, F32Array output,
                                       int size, NDRange range) {
        cc.dispatchKernel(range, () -> multiplyBFloat(left, right, output, size));
    }

    static void run(ParseArgs.Options options, String name, boolean bfloat) {
        int size = options.size();
        if (size <= 0 || size % TILE_SIZE != 0 || options.iterations() <= 0) {
            throw new IllegalArgumentException("SIMD-group matmul requires a positive size divisible by 8 and at least one iteration");
        }

        int elements = Math.multiplyExact(size, size);
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        if (!accelerator.backend.getName().equals("hat.backend.ffi.MetalBackend")) {
            throw new UnsupportedOperationException("SIMD-group matmul requires the Metal backend");
        }

        var range = NDRange.NDRange2D.of(NDRange.Global2D.of(size, size), NDRange.Local2D.of(128, 2),
                NDRange.Tile2D.of(TILE_SIZE, TILE_SIZE), NDRange.Warp2D.of(true, false));
        var output = F32Array.create(accelerator, elements);
        var random = new Random(19);
        var hostLeft = new float[elements];
        var hostRight = new float[elements];
        Compute dispatch;
        if (bfloat) {
            var left = BF16Array.create(accelerator, elements);
            var right = BF16Array.create(accelerator, elements);
            for (int i = 0; i < elements; i++) {
                BF16 a = BF16.of(random.nextFloat() - 0.5f);
                BF16 b = BF16.of(random.nextFloat() - 0.5f);
                left.array(i).value(a.value());
                right.array(i).value(b.value());
                hostLeft[i] = BF16.bfloat162float(a);
                hostRight[i] = BF16.bfloat162float(b);
            }
            dispatch = (@Reflect Compute) cc -> dispatchBFloat(cc, left, right, output, size, range);
        } else {
            var left = F16Array.create(accelerator, elements);
            var right = F16Array.create(accelerator, elements);
            for (int i = 0; i < elements; i++) {
                F16 a = F16.of(random.nextFloat() - 0.5f);
                F16 b = F16.of(random.nextFloat() - 0.5f);
                left.array(i).value(a.value());
                right.array(i).value(b.value());
                hostLeft[i] = F16.f16ToFloat(a);
                hostRight[i] = F16.f16ToFloat(b);
            }
            dispatch = (@Reflect Compute) cc -> dispatchHalf(cc, left, right, output, size, range);
        }

        float[] reference = options.checkResult() ? referenceProduct(hostLeft, hostRight, size) : null;
        var timers = new ArrayList<Long>();
        for (int i = 0; i < options.iterations(); i++) {
            long start = System.nanoTime();
            accelerator.compute(dispatch);
            long elapsed = System.nanoTime() - start;
            timers.add(elapsed);
            if (options.verbose()) {
                IO.println("Elapsed Time: " + elapsed + " ns");
            }

            if (reference != null && (i == 0 || i == options.iterations() - 1)) {
                checkOutput(output, reference);
            }
        }

        String label = name + "-" + size;
        dumpStatsToCSVFile(List.of(timers), List.of(label), "table-results-mxm-" + label + ".csv");
    }

    private static float[] referenceProduct(float[] left, float[] right, int size) {
        var result = new float[left.length];
        for (int row = 0; row < size; row++) {
            int rowOffset = row * size;
            for (int k = 0; k < size; k++) {
                float a = left[rowOffset + k];
                int rightOffset = k * size;
                for (int col = 0; col < size; col++) {
                    result[rowOffset + col] += a * right[rightOffset + col];
                }
            }
        }
        return result;
    }

    private static void checkOutput(F32Array output, float[] reference) {
        float maxError = 0.0f;
        for (int i = 0; i < reference.length; i++) {
            float actual = output.array(i);
            float expected = reference[i];
            float error = Math.abs(expected - actual);
            // SIMD-group accumulation may group products differently from the sequential reference.
            if (!(error <= 1.0e-4f + 1.0e-5f * Math.abs(expected))) {
                throw new AssertionError("Mismatched SIMD-group result at " + i + ", expected " + expected
                        + ", got " + actual);
            }
            maxError = Math.max(maxError, error);
        }
        IO.println("Result is correct! Checked " + reference.length + " values, maximum absolute error " + maxError);
    }
}
