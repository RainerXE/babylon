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
import hat.backend.Backend;
import hat.buffer.F32ArrayPadded;
import jdk.incubator.code.Reflect;

import java.lang.invoke.MethodHandles;
import java.util.Random;

public class MatMulChecks {
    public static void main(String[] args) throws IllegalAccessException {
        var lookup = MethodHandles.privateLookupIn(Main.class, MethodHandles.lookup());
        var accelerator = new Accelerator(lookup, Backend.FIRST);
        checkVectorizedMatMul(accelerator, 64);
        checkVectorizedMatMul(accelerator, 128);
        checkVectorizedMatMul(accelerator, 192);
        IO.println("Vectorized FP32 MatMul matched the CPU reference on " + accelerator.backend.getName());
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
}
