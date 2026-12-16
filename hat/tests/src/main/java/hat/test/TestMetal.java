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
package hat.test;

import hat.Accelerator;
import hat.ComputeContext;
import hat.NDRange;
import hat.backend.Backend;
import hat.buffer.BF16Array;
import hat.buffer.F16Array;
import hat.buffer.F32Array;
import hat.buffer.F32ArrayPadded;
import hat.buffer.S32Array;
import hat.test.annotation.HatTest;
import hat.test.exceptions.HATTestBackendNotSupported;
import hat.types.F16;
import hat.types.Float2;
import hat.types.Float4;
import jdk.incubator.code.Reflect;

import java.lang.invoke.MethodHandles;

import static hat.KernelContext.*;
import static hat.test.exceptions.HATAsserts.assertEquals;
import static hat.test.exceptions.HATAsserts.assertTrue;

public class TestMetal {

    private static Accelerator accelerator() {
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        if (!accelerator.backend.getName().equals("hat.backend.ffi.MetalBackend")) {
            throw new HATTestBackendNotSupported("Requires the Metal provider");
        }
        return accelerator;
    }

    @Reflect
    private static int groupValue() {
        return LIX() + 2 * LIY() + 4 * LIZ() + 8 * BIX() + 16 * BIY() + 32 * BIZ();
    }

    @Reflect
    private static int gridValue() {
        return 2 * GSX() + 3 * GSY() + 4 * GSZ()
                + 5 * LSX() + 6 * LSY() + 7 * LSZ()
                + 8 * BSX() + 9 * BSY() + 10 * BSZ() + WRS();
    }

    @Reflect
    private static void coordinates(S32Array output, int bias) {
        int position = GIX() + GSX() * (GIY() + GSY() * GIZ());
        output.array(position, groupValue() + gridValue() + bias);
    }

    @Reflect
    private static void runCoordinates(ComputeContext cc, S32Array output, int bias, NDRange range) {
        cc.dispatchKernel(range, () -> coordinates(output, bias));
    }

    @HatTest
    @Reflect
    public static void testCoordinatesAndRepeatedDispatch() {
        var accelerator = accelerator();
        var output = S32Array.create(accelerator, 64);
        int bias = 11;
        var range = NDRange.of3D(4, 4, 4, 2, 2, 2);
        accelerator.compute(cc -> runCoordinates(cc, output, bias, range));
        int origin = output.array(0);
        // The difference from the known grid contribution is the reported SIMD width.
        assertTrue(origin > 126 + bias);
        assertEquals(origin + 63, output.array(63));

        var next = S32Array.create(accelerator, 64);
        accelerator.compute(cc -> runCoordinates(cc, next, bias, range));
        assertEquals(origin, next.array(0));
        assertEquals(origin + 63, next.array(63));
        assertEquals(origin, output.array(0));

        var smaller = NDRange.of3D(2, 2, 2, 2, 2, 2);
        accelerator.compute(cc -> runCoordinates(cc, next, bias, smaller));
        assertEquals(origin - 45, next.array(0));
        assertEquals(origin - 38, next.array(7));
    }

    @HatTest
    @Reflect
    public static void testDispatchErrorAndRecovery() {
        var accelerator = accelerator();
        var output = S32Array.create(accelerator, 64);
        int bias = 0;
        var invalid = NDRange.of3D(4, 4, 4, 2048, 2, 2);
        try {
            accelerator.compute(cc -> runCoordinates(cc, output, bias, invalid));
            throw new AssertionError("Oversized Metal threadgroup was accepted");
        } catch (RuntimeException expected) {
            checkFailure(expected, IllegalStateException.class, "threadgroup exceeds");
        }
        assertEquals(0, output.array(63));

        var valid = NDRange.of3D(4, 4, 4, 2, 2, 2);
        accelerator.compute(cc -> runCoordinates(cc, output, bias, valid));
        assertEquals(output.array(0) + 63, output.array(63));
    }

    @Reflect
    private static void narrowDouble(F32Array output, float value) {
        output.array(GIX(), (float) Math.sqrt(value));
    }

    @Reflect
    private static void runDouble(ComputeContext cc, F32Array output, float value) {
        cc.dispatchKernel(NDRange.of1D(1), () -> narrowDouble(output, value));
    }

    @HatTest
    @Reflect
    public static void testUnsupportedDouble() {
        var accelerator = accelerator();
        var output = F32Array.create(accelerator, 1);
        float value = 2.0f;
        try {
            accelerator.compute(cc -> runDouble(cc, output, value));
            throw new AssertionError("Double-precision Metal kernel was accepted");
        } catch (RuntimeException expected) {
            checkFailure(expected, UnsupportedOperationException.class, "double");
        }
    }

    @Reflect
    private static void barrierKernel(S32Array output) {
        barrier();
        output.array(GIX(), GIX());
    }

    @Reflect
    private static void runBarrier(ComputeContext cc, S32Array output) {
        cc.dispatchKernel(NDRange.of1D(5, 4), () -> barrierKernel(output));
    }

    @HatTest
    @Reflect
    public static void testPartialThreadgroupWithBarrier() {
        var accelerator = accelerator();
        var output = S32Array.create(accelerator, 5);
        accelerator.compute(cc -> runBarrier(cc, output));
        for (int i = 0; i < output.length(); i++) {
            assertEquals(i, output.array(i));
        }
    }

    @Reflect
    private static void writeTail(S32Array first, S32Array second) {
        first.array(64, 34);
        second.array(64, second.array(64) + 7);
    }

    @Reflect
    private static void runWriteTail(ComputeContext cc, S32Array first, S32Array second) {
        cc.dispatchKernel(NDRange.of1D(1), () -> writeTail(first, second));
    }

    @HatTest
    @Reflect
    public static void testAliasingAndDifferentBufferLengths() {
        var accelerator = accelerator();
        var first = S32Array.create(accelerator, 65);
        var second = S32Array.create(accelerator, 67);
        second.array(64, 91);

        accelerator.compute(cc -> runWriteTail(cc, first, second));
        assertEquals(34, first.array(64));
        assertEquals(98, second.array(64));

        accelerator.compute(cc -> runWriteTail(cc, first, first));
        assertEquals(41, first.array(64));
        assertEquals(98, second.array(64));
    }

    @Reflect
    private static void halfRounding(F16Array input, F16Array output, F32Array widened) {
        F16 a = input.array(0);
        F16 b = F16.of(F16.f16ToFloat(a));
        F16 product = F16.mul(a, b);
        F16 sum = F16.add(product, input.array(1));
        F16 mixed = F16.mul(widened.array(1), a);
        output.array(0).value(product.value());
        output.array(1).value(sum.value());
        output.array(2).value(mixed.value());
        widened.array(0, F16.f16ToFloat(sum));
    }

    @Reflect
    private static void runHalfRounding(ComputeContext cc, F16Array input, F16Array output, F32Array widened) {
        cc.dispatchKernel(NDRange.of1D(1), () -> halfRounding(input, output, widened));
    }

    @HatTest
    @Reflect
    public static void testHalfRounding() {
        var accelerator = accelerator();
        var input = F16Array.create(accelerator, 2);
        var output = F16Array.create(accelerator, 3);
        var widened = F32Array.create(accelerator, 2);
        // The rounded product cancels exactly, while a fused operation yields a normal FP16 value.
        input.array(0).value(F16.of(1.5f + 0x1.0p-10f).value());
        input.array(1).value(F16.of(-2.25390625f).value());
        widened.array(1, -0.75f);

        accelerator.compute(cc -> runHalfRounding(cc, input, output, widened));

        F16 product = F16.mul(input.array(0), input.array(0));
        F16 sum = F16.add(product, input.array(1));
        assertEquals(product.value(), output.array(0).value());
        assertEquals(sum.value(), output.array(1).value());
        assertEquals(F16.mul(-0.75f, input.array(0)).value(), output.array(2).value());
        assertEquals(F16.f16ToFloat(sum), widened.array(0), 0.0f);
    }

    @Reflect
    private static void copyBFloat16(BF16Array input, BF16Array output) {
        output.array(0).value(input.array(0).value());
    }

    @Reflect
    private static void runBFloat16(ComputeContext cc, BF16Array input, BF16Array output) {
        cc.dispatchKernel(NDRange.of1D(1), () -> copyBFloat16(input, output));
    }

    @HatTest
    @Reflect
    public static void testUnsupportedBFloat16() {
        var accelerator = accelerator();
        var input = BF16Array.create(accelerator, 1);
        var output = BF16Array.create(accelerator, 1);
        try {
            accelerator.compute(cc -> runBFloat16(cc, input, output));
            throw new AssertionError("A BF16 kernel was accepted by Metal");
        } catch (RuntimeException expected) {
            checkFailure(expected, UnsupportedOperationException.class, "BF16 operations");
        }
    }

    @Reflect
    private static void unalignedVectors(F32ArrayPadded input, F32ArrayPadded output) {
        Float4.MutableImpl a = input.float4View(1);
        a.w(a.w() * 2.0f);
        Float4 b = Float4.of(1.0f, 2.0f, 3.0f, 4.0f);
        Float4 sum = Float4.add(a, b);
        output.storeFloat4View(sum, 1);

        Float2 c = input.float2View(5);
        Float2 d = Float2.of(2.0f, 4.0f);
        Float2 product = Float2.mul(c, d);
        output.storeFloat2View(product, 5);
    }

    @Reflect
    private static void runUnalignedVectors(ComputeContext cc, F32ArrayPadded input, F32ArrayPadded output) {
        cc.dispatchKernel(NDRange.of1D(1), () -> unalignedVectors(input, output));
    }

    @HatTest
    @Reflect
    public static void testUnalignedVectors() {
        var accelerator = accelerator();
        var input = F32ArrayPadded.createFrom(accelerator, new float[] { 0, 2, 4, 6, 8, 10, 12, 0 });
        var output = F32ArrayPadded.createFrom(accelerator, new float[] { -1, 0, 0, 0, 0, 0, 0, -1 });

        accelerator.compute(cc -> runUnalignedVectors(cc, input, output));

        float[] expected = { -1, 3, 6, 9, 20, 20, 48, -1 };
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], output.array(i), 0.0f);
        }
    }

    @Reflect
    private static void runTile(ComputeContext cc, S32Array output) {
        cc.dispatchTile(NDRange.of1D(5, 1), () -> barrierKernel(output));
    }

    @HatTest
    @Reflect
    public static void testUnsupportedTile() {
        var accelerator = accelerator();
        var output = S32Array.create(accelerator, 5);
        try {
            accelerator.compute(cc -> runTile(cc, output));
            throw new AssertionError("A tile kernel was accepted by Metal");
        } catch (RuntimeException expected) {
            checkFailure(expected, UnsupportedOperationException.class, "tile kernels");
        }
    }

    private static int unreflected(int value) {
        return value + 1;
    }

    @Reflect
    private static void callUnreflectedHelper(S32Array output) {
        output.array(GIX(), unreflected(GIX()));
    }

    @Reflect
    private static void runUnreflectedHelper(ComputeContext cc, S32Array output) {
        cc.dispatchKernel(NDRange.of1D(1), () -> callUnreflectedHelper(output));
    }

    @HatTest
    @Reflect
    public static void testUnreflectedHelperDiagnostic() {
        var accelerator = accelerator();
        var output = S32Array.create(accelerator, 1);
        try {
            accelerator.compute(cc -> runUnreflectedHelper(cc, output));
            throw new AssertionError("An unreflected kernel helper was accepted by Metal");
        } catch (RuntimeException expected) {
            checkFailure(expected, UnsupportedOperationException.class, "reflected function");
        }
    }

    private static void checkFailure(Throwable error, Class<? extends Throwable> type, String message) {
        while (error.getCause() != null) {
            error = error.getCause();
        }
        if (!type.isInstance(error) || !error.getMessage().contains(message)) {
            throw new AssertionError("Unexpected Metal failure", error);
        }
    }
}
