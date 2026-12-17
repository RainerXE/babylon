/*
 * Copyright (c) 2025-2026, Oracle and/or its affiliates. All rights reserved.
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
package hat.test;

import hat.Accelerator;
import hat.ComputeContext;

import static hat.KernelContext.*;
import hat.NDRange;
import hat.backend.Backend;
import hat.buffer.F32Array;
import hat.buffer.S32Array;
import hat.test.annotation.HatTest;
import hat.test.exceptions.HATAsserts;
import jdk.incubator.code.Reflect;

import java.lang.invoke.MethodHandles;
import java.util.List;
import java.util.Random;

public class TestArrays {

    @Reflect
    public static int squareit(int v) {
        return v * v;

    }

    @Reflect
    public static void squareKernel( S32Array array) {
        if (GIX() < GSX()) {
            int value = array.array(GIX());
            array.array(GIX(), squareit(value));
        }
    }

    @Reflect
    public static void square(ComputeContext cc, S32Array array) {
        cc.dispatchKernel(NDRange.of1D(array.length()),()-> squareKernel( array));
    }

    @Reflect
    private static void advance(S32Array array) {
        int index = GIX();
        array.array(index, array.array(index) * 2 + 3);
    }

    @Reflect
    private static void repeatAdvance(ComputeContext cc, S32Array array, int repetitions) {
        cc.dispatchKernel(NDRange.of1D(64, 16), repetitions, () -> advance(array));
    }

    @Reflect
    private static void batchAdvance(ComputeContext cc, S32Array first, S32Array second) {
        cc.dispatchKernelBatch(List.of());
        cc.dispatchKernelBatch(List.of(
                new ComputeContext.KernelDispatch(NDRange.of1D(48, 16), () -> advance(first)),
                new ComputeContext.KernelDispatch(NDRange.of1D(32, 16), () -> advance(second)),
                new ComputeContext.KernelDispatch(NDRange.of1D(16, 16), () -> advance(first))));
    }

    @HatTest
    @Reflect
    public static void testIndependentDispatchBatch() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        var first = S32Array.create(accelerator, 65);
        var second = S32Array.create(accelerator, 65);
        first.fill(i -> i);
        second.fill(i -> i + 10);
        accelerator.compute(cc -> batchAdvance(cc, first, second));
        for (int i = 0; i < 65; i++) {
            int expected = i;
            if (i < 48) expected = expected * 2 + 3;
            if (i < 16) expected = expected * 2 + 3;
            HATAsserts.assertEquals(expected, first.array(i));
            HATAsserts.assertEquals(i < 32 ? 2 * (i + 10) + 3 : i + 10, second.array(i));
        }
    }

    @HatTest
    @Reflect
    public static void testRepeatedDispatch() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        var array = S32Array.create(accelerator, 65);
        array.fill(i -> i);
        int total = 0;
        for (int repetitions : new int[]{1, 8, 2}) {
            accelerator.compute(cc -> repeatAdvance(cc, array, repetitions));
            total += repetitions;
            for (int i = 0; i < 64; i++) {
                HATAsserts.assertEquals(((i + 3) << total) - 3, array.array(i));
            }
            HATAsserts.assertEquals(64, array.array(64));
        }

        for (int repetitions : new int[]{0, -1}) {
            try {
                accelerator.compute(cc -> repeatAdvance(cc, array, repetitions));
                throw new AssertionError("Accepted a non-positive repeat count");
            } catch (RuntimeException error) {
                Throwable cause = error;
                while (cause.getCause() != null) {
                    cause = cause.getCause();
                }
                HATAsserts.assertTrue(cause instanceof IllegalArgumentException);
            }
            HATAsserts.assertEquals((3 << total) - 3, array.array(0));
        }
    }

    @Reflect
    public static void vectorAddition( S32Array arrayA, S32Array arrayB, S32Array arrayC) {
        if (GIX() < GSX()) {
            int valueA = arrayA.array(GIX());
            int valueB = arrayB.array(GIX());
            arrayC.array(GIX(), (valueA + valueB));
        }
    }

    @Reflect
    public static void vectorAdd(ComputeContext cc, S32Array arrayA, S32Array arrayB, S32Array arrayC) {
        cc.dispatchKernel(NDRange.of1D(arrayA.length()),() -> vectorAddition( arrayA, arrayB, arrayC));
    }

    @Reflect
    public static void saxpy( F32Array arrayA, F32Array arrayB, F32Array arrayC, float alpha) {
        if (GIX() < GSX()) {
            float valueA = arrayA.array(GIX());
            float valueB = arrayB.array(GIX());
            float result = alpha * valueA + valueB;
            arrayC.array(GIX(), result);
        }
    }

    @Reflect
    public static void computeSaxpy(ComputeContext cc, F32Array arrayA, F32Array arrayB, F32Array arrayC, float alpha) {
        cc.dispatchKernel(NDRange.of1D(arrayA.length()),()-> saxpy(arrayA, arrayB, arrayC, alpha)
        );
    }

    @HatTest
    @Reflect
    public static void testHelloHat() {
        final int size = 64;
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        var array = S32Array.create(accelerator, size);

        // Initialize array
        for (int i = 0; i < array.length(); i++) {
            array.array(i, i);
        }

        // Blocking call
        accelerator.compute(cc -> TestArrays.square(cc, array));

        S32Array test = S32Array.create(accelerator, size);

        for (int i = 0; i < test.length(); i++) {
            test.array(i, squareit(i));
        }

        for (int i = 0; i < test.length(); i++) {
            HATAsserts.assertEquals(test.array(i), array.array(i));
        }
    }

    @HatTest
    @Reflect
    public static void testVectorAddition() {
        final int size = 8192;
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        var arrayA = S32Array.create(accelerator, size);
        var arrayB = S32Array.create(accelerator, size);
        var arrayC = S32Array.create(accelerator, size);

        // Initialize array
        arrayA.fill(i -> i);
        arrayB.fill(i -> 100 + i);

        accelerator.compute(cc ->
                TestArrays.vectorAdd(cc, arrayA, arrayB, arrayC));

        S32Array test = S32Array.create(accelerator, size);

        for (int i = 0; i < test.length(); i++) {
            test.array(i, arrayA.array(i) + arrayB.array(i));
        }

        for (int i = 0; i < test.length(); i++) {
            HATAsserts.assertEquals(test.array(i), arrayC.array(i));
        }
    }

    @HatTest
    @Reflect
    public static void testVectorSaxpy() {
        final int size = 8192;
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        var arrayA = F32Array.create(accelerator, size);
        var arrayB = F32Array.create(accelerator, size);
        var arrayC = F32Array.create(accelerator, size);

        // Initialize array
        Random r = new Random(71);
        for (int i = 0; i < arrayA.length(); i++) {
            arrayA.array(i, r.nextFloat());
            arrayB.array(i, r.nextFloat());
        }

        var alpha = 0.2f;
        accelerator.compute(cc ->
                TestArrays.computeSaxpy(cc, arrayA, arrayB, arrayC, alpha));

        F32Array test = F32Array.create(accelerator, size);

        for (int i = 0; i < test.length(); i++) {
            test.array(i, alpha * arrayA.array(i) + arrayB.array(i));
        }

        for (int i = 0; i < test.length(); i++) {
            HATAsserts.assertEquals(test.array(i), arrayC.array(i), 0.01f);
        }
    }

    @HatTest
    @Reflect
    public static void testSmallGrid() {

        final int size = 50;
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        var arrayA = F32Array.create(accelerator, size);
        var arrayB = F32Array.create(accelerator, size);
        var arrayC = F32Array.create(accelerator, size);

        // Initialize array
        Random r = new Random(71);
        for (int i = 0; i < arrayA.length(); i++) {
            arrayA.array(i, r.nextFloat());
            arrayB.array(i, r.nextFloat());
        }

        var alpha = 0.2f;
        accelerator.compute(cc ->
                TestArrays.computeSaxpy(cc, arrayA, arrayB, arrayC, alpha));

        F32Array test = F32Array.create(accelerator, size);

        for (int i = 0; i < test.length(); i++) {
            test.array(i, alpha * arrayA.array(i) + arrayB.array(i));
        }

        for (int i = 0; i < test.length(); i++) {
            HATAsserts.assertEquals(test.array(i), arrayC.array(i), 0.01f);
        }
    }

}
