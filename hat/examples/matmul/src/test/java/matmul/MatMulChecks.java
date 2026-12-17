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
import hat.NDRange;
import hat.backend.Backend;
import hat.buffer.BF16Array;
import hat.buffer.F16Array;
import hat.buffer.F32Array;
import hat.buffer.F32ArrayPadded;
import hat.types.BF16;
import hat.types.F16;
import jdk.incubator.code.Reflect;

import java.lang.invoke.MethodHandles;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.function.Consumer;

public class MatMulChecks {
    public static void main(String[] args) throws IllegalAccessException {
        checkBatchSize();
        checkPairedTiming();
        checkBFloatDispatchRange();
        var lookup = MethodHandles.privateLookupIn(Main.class, MethodHandles.lookup());
        var accelerator = new Accelerator(lookup, Backend.FIRST);
        checkVectorizedMatMul(accelerator, 64);
        checkVectorizedMatMul(accelerator, 128);
        checkVectorizedMatMul(accelerator, 192);
        IO.println("Vectorized FP32 MatMul matched the CPU reference on " + accelerator.backend.getName());

        if (accelerator.backend.getName().equals("hat.backend.ffi.MetalBackend")) {
            var tensorLookup = MethodHandles.privateLookupIn(SimdGroupMatMul.class, MethodHandles.lookup());
            var tensorAccelerator = new Accelerator(tensorLookup, accelerator.backend);
            for (boolean bfloat : new boolean[]{false, true}) {
                checkSimdGroupMatMul(tensorAccelerator, 24, false, bfloat);
                // A full block and all three possible partial block widths and heights.
                for (int size : new int[]{64, 40, 48, 56}) {
                    checkSimdGroupMatMul(tensorAccelerator, size, true, bfloat);
                }
            }
            checkIndependentMatMul(tensorAccelerator, 24, false);
            checkIndependentMatMul(tensorAccelerator, 40, true);
            checkIndependentMatMul(tensorAccelerator, 1024, true);
            checkSimdGroupMatMul(tensorAccelerator, 1024, true, true);
            IO.println("FP16 and BF16 SIMD-group MatMul matched the CPU reference on Metal");
        }
    }

    private static void checkBFloatDispatchRange() {
        var wide = SimdGroupMatMul.dispatchRange(1024, true, true);
        if (!wide.global().equals(NDRange.Global2D.of(1024, 1024))
                || !wide.tile().equals(NDRange.Tile2D.of(64, 32))
                || !wide.local().equals(NDRange.Local2D.of(64, 2))) {
            throw new AssertionError("Expected a 32-row by 64-column BF16 tile with four SIMD groups");
        }
        for (int size : new int[]{512, 1056}) {
            var regular = SimdGroupMatMul.dispatchRange(size, true, true);
            if (!regular.tile().equals(NDRange.Tile2D.of(32, 32))
                    || !regular.local().equals(NDRange.Local2D.of(64, 1))) {
                throw new AssertionError("Expected the regular BF16 block at size " + size);
            }
        }
        var small = SimdGroupMatMul.dispatchRange(128, false, true);
        var half = SimdGroupMatMul.dispatchRange(2048, true, false);
        if (!small.tile().equals(NDRange.Tile2D.of(8, 8))
                || !half.tile().equals(NDRange.Tile2D.of(32, 32))) {
            throw new AssertionError("Unexpected tile size for small BF16 or blocked FP16");
        }
    }

    private static void checkPairedTiming() {
        var calls = new ArrayList<String>();
        var timings = SimdGroupMatMul.measurePaired(3, 8,
                separate -> calls.add(separate ? "separate" : "batched"),
                separate -> calls.add(separate ? "check separate" : "check batched"));
        var expected = List.of("check separate", "check batched",
                "separate", "batched", "batched", "separate",
                "separate", "batched", "batched", "separate",
                "separate", "batched", "batched", "separate",
                "separate", "batched", "batched", "separate",
                "check separate", "check batched");
        if (!calls.equals(expected)) {
            throw new AssertionError("Paired warmups, alternating order or correctness checks are wrong: " + calls);
        }
        if (timings.size() != 2 || timings.stream().anyMatch(series ->
                series.size() != 3 || series.stream().anyMatch(ns -> ns < 0))) {
            throw new AssertionError("Expected three measured samples per submission mode");
        }
    }

    @Reflect
    private static void checkIndependentMatMul(Accelerator accelerator, int size, boolean blocked) {
        int elements = size * size;
        var halfLeft = F16Array.create(accelerator, elements);
        var halfRight = F16Array.create(accelerator, elements);
        var bfloatLeft = BF16Array.create(accelerator, elements);
        var bfloatRight = BF16Array.create(accelerator, elements);
        var left = new Object[]{halfLeft, bfloatLeft};
        var right = new Object[]{halfRight, bfloatRight};
        var outputs = new F32Array[]{F32Array.create(accelerator, elements + 1), F32Array.create(accelerator, elements + 1)};
        float bfloatScale = 0x1.0p20f;
        for (int i = 0; i < elements; i++) {
            boolean diagonal = i / size == i % size;
            halfLeft.array(i).value(F16.of(i % 11 - 5).value());
            halfRight.array(i).value(F16.of(diagonal ? 2 : 0).value());
            bfloatLeft.array(i).value(BF16.of((i % 7 - 3) * bfloatScale).value());
            bfloatRight.array(i).value(BF16.of(diagonal ? -3.0f / bfloatScale : 0.0f).value());
        }
        var halfRange = SimdGroupMatMul.dispatchRange(size, blocked, false);
        var bfloatRange = SimdGroupMatMul.dispatchRange(size, blocked, true);
        Consumer<Boolean> dispatch = mode -> {
            boolean serial = mode;
            accelerator.compute((@Reflect Compute) cc -> SimdGroupMatMul.dispatchIndependent(cc,
                    left, right, outputs, size, halfRange, bfloatRange, blocked, serial));
        };
        SimdGroupMatMul.measurePaired(2, outputs.length, dispatch, mode -> {
            for (var output : outputs) {
                for (int i = 0; i <= elements; i++) {
                    output.array(i, Float.NaN);
                }
            }
            dispatch.accept(mode);
            for (int i = 0; i < elements; i++) {
                if (outputs[0].array(i) != 2 * (i % 11 - 5) || outputs[1].array(i) != -3 * (i % 7 - 3)) {
                    throw new AssertionError("Wrong mixed-precision batch result at " + i);
                }
            }
            if (!Float.isNaN(outputs[0].array(elements)) || !Float.isNaN(outputs[1].array(elements))) {
                throw new AssertionError("Independent SIMD-group batch overwrote an output tail");
            }
        });
    }

    private static void checkBatchSize() {
        if (SimdGroupMatMul.batchSize(new String[]{"--size=128"}) != 1
                || SimdGroupMatMul.batchSize(new String[]{"--batch-size=8"}) != 8) {
            throw new AssertionError("Wrong SIMD-group batch size");
        }
        for (String value : new String[]{"0", "-1", "invalid"}) {
            try {
                SimdGroupMatMul.batchSize(new String[]{"--batch-size=" + value});
                throw new AssertionError("Accepted invalid SIMD-group batch size " + value);
            } catch (IllegalArgumentException expected) {
                // Invalid counts must be rejected before creating a Metal accelerator.
            }
        }
    }

    @Reflect
    private static void checkVectorizedMatMul(Accelerator accelerator, int size) {
        int elements = size * size;
        var left = F32ArrayPadded.create(accelerator, elements);
        var right = F32ArrayPadded.create(accelerator, elements);
        var result = F32ArrayPadded.create(accelerator, elements + 4);
        var random = new Random(11);
        Compute dispatch = (@Reflect Compute) cc ->
                Main.matrixMultiply2DRegisterTilingVectorizedAccesses(cc, left, right, result, size);

        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < elements; i++) {
                left.array(i, random.nextInt(-8, 9) * 0.25f);
                right.array(i, random.nextInt(-8, 9) * 0.25f);
                result.array(i, Float.NaN);
            }
            for (int i = elements; i < result.length(); i++) {
                result.array(i, 123.0f);
            }

            accelerator.compute(dispatch);

            for (int row = 0; row < size; row++) {
                for (int col = 0; col < size; col++) {
                    float expected = 0.0f;
                    for (int k = 0; k < size; k++) {
                        expected += left.array(row * size + k) * right.array(k * size + col);
                    }
                    float actual = result.array(row * size + col);
                    if (actual != expected) {
                        throw new AssertionError("Wrong result at (" + row + ", " + col + ") for size "
                                + size + ", expected " + expected + ", got " + actual);
                    }
                }
            }
            for (int i = elements; i < result.length(); i++) {
                if (result.array(i) != 123.0f) {
                    throw new AssertionError("MatMul wrote past the output matrix at " + i);
                }
            }
        }
    }

    @Reflect
    private static void checkSimdGroupMatMul(Accelerator accelerator, int size, boolean blocked, boolean bfloat) {
        int elements = size * size;
        var hostLeft = new float[elements];
        var hostRight = new float[elements];
        var random = new Random(20);
        for (int i = 0; i < elements; i++) {
            hostLeft[i] = random.nextInt(-16, 17) * 0.125f;
            hostRight[i] = random.nextInt(-16, 17) * 0.125f;
        }

        var output = F32Array.create(accelerator, elements + 4);
        for (int i = 0; i < output.length(); i++) {
            output.array(i, Float.NaN);
        }
        var range = SimdGroupMatMul.dispatchRange(size, blocked, bfloat);
        int repetitions = 8;
        if (bfloat) {
            var left = BF16Array.create(accelerator, elements);
            var right = BF16Array.create(accelerator, elements);
            for (int i = 0; i < elements; i++) {
                left.array(i).value(BF16.of(hostLeft[i]).value());
                right.array(i).value(BF16.of(hostRight[i]).value());
            }
            accelerator.compute((@Reflect Compute) cc ->
                    SimdGroupMatMul.dispatchBFloat(cc, left, right, output, size, range, blocked, repetitions));
        } else {
            var left = F16Array.create(accelerator, elements);
            var right = F16Array.create(accelerator, elements);
            for (int i = 0; i < elements; i++) {
                left.array(i).value(F16.of(hostLeft[i]).value());
                right.array(i).value(F16.of(hostRight[i]).value());
            }
            accelerator.compute((@Reflect Compute) cc ->
                    SimdGroupMatMul.dispatchHalf(cc, left, right, output, size, range, blocked, repetitions));
        }

        for (int row = 0; row < size; row++) {
            for (int col = 0; col < size; col++) {
                float expected = 0.0f;
                for (int k = 0; k < size; k++) {
                    expected += hostLeft[row * size + k] * hostRight[k * size + col];
                }
                float actual = output.array(row * size + col);
                if (actual != expected) {
                    throw new AssertionError("Wrong SIMD-group result at (" + row + ", " + col + ") for size "
                            + size + ", expected " + expected + ", got " + actual);
                }
            }
        }
        for (int i = elements; i < output.length(); i++) {
            if (!Float.isNaN(output.array(i))) {
                throw new AssertionError("SIMD-group matmul wrote past the output matrix at " + i);
            }
        }
    }
}
