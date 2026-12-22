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
import hat.buffer.Uniforms;
import hat.test.annotation.HatTest;
import hat.test.exceptions.HATTestBackendNotSupported;
import hat.types.BF16;
import hat.types.F16;
import hat.types.F32;
import hat.types.Float2;
import hat.types.Float4;
import hat.types.Tensor;
import hat.types.ivec2;
import hat.types.mat2;
import hat.types.mat3;
import hat.types.vec2;
import hat.types.vec3;
import hat.types.vec4;
import jdk.incubator.code.Reflect;
import optkl.ifacemapper.MappableIface;

import java.lang.invoke.MethodHandles;
import java.util.List;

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
    private static void shaderVectors(@MappableIface.RW F32Array output) {
        vec2 xy = vec2.vec2(2.0f, -3.0f);
        vec3 xyz = vec3.vec3(xy, 5.0f);
        vec4 xyzw = vec4.vec4(xyz, -7.0f);
        ivec2 ij = ivec2.ivec2(-11, 13);
        output.array(0, xyzw.x());
        output.array(1, xyzw.y());
        output.array(2, xyzw.z());
        output.array(3, xyzw.w());
        output.array(4, vec3.vec3(17.0f, 19.0f, 23.0f).y());
        output.array(5, vec4.vec4(xy, 29.0f, 31.0f).z());
        output.array(6, vec4.vec4(37.0f).w());
        output.array(7, (float) ij.x());
        output.array(8, (float) ij.y());
    }

    @Reflect
    private static void runShaderVectors(ComputeContext cc, F32Array output) {
        cc.dispatchKernel(NDRange.of1D(1), () -> shaderVectors(output));
    }

    @HatTest
    @Reflect
    public static void testShaderVectors() {
        var accelerator = accelerator();
        var output = F32Array.create(accelerator, 9);
        accelerator.compute(cc -> runShaderVectors(cc, output));
        float[] expected = {2, -3, 5, -7, 19, 29, 37, -11, 13};
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], output.array(i), 0.0f);
        }
    }

    @Reflect
    private static vec4 mainImage(Uniforms input) {
        return input.fragColor();
    }

    @Reflect
    private static void shaderUniforms(@MappableIface.RO Uniforms input, @MappableIface.RW F32Array output) {
        vec2 coord = input.fragCoord();
        vec4 color = mainImage(input);
        vec3 size = input.iResolution();
        ivec2 mouse = input.iMouse();
        output.array(0, coord.x());
        output.array(1, input.fragCoord().y());
        output.array(2, color.x());
        output.array(3, color.y());
        output.array(4, color.z());
        output.array(5, input.fragColor().w());
        output.array(6, size.x());
        output.array(7, size.y());
        output.array(8, input.iResolution().z());
        output.array(9, (float) mouse.x());
        output.array(10, (float) input.iMouse().y());
        output.array(11, input.iTime());
        output.array(12, (float) (input.iFrame() >> 32));
    }

    @Reflect
    private static void runShaderUniforms(ComputeContext cc, Uniforms input, F32Array output) {
        cc.dispatchKernel(NDRange.of1D(1), () -> shaderUniforms(input, output));
    }

    @HatTest
    @Reflect
    public static void testShaderUniforms() {
        var accelerator = accelerator();
        var input = Uniforms.create(accelerator);
        input.fragCoord().x(2.5f);
        input.fragCoord().y(-3.5f);
        input.fragColor().x(5.5f);
        input.fragColor().y(-7.5f);
        input.fragColor().z(11.5f);
        input.fragColor().w(-13.5f);
        input.iResolution().x(17.0f);
        input.iResolution().y(19.0f);
        input.iResolution().z(23.0f);
        input.iMouse().x(-29);
        input.iMouse().y(31);
        input.iTime(37.25f);
        input.iFrame(41L << 32);
        var output = F32Array.create(accelerator, 13);
        accelerator.compute(cc -> runShaderUniforms(cc, input, output));
        float[] expected = {2.5f, -3.5f, 5.5f, -7.5f, 11.5f, -13.5f, 17.0f, 19.0f, 23.0f, -29, 31, 37.25f, 41};
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], output.array(i), 0.0f);
        }
    }

    @Reflect
    private static void shaderVectorHelpers(@MappableIface.RW F32Array output) {
        vec2 xy = vec2.vec2(2.0f, -3.0f);
        vec3 xyz = vec3.vec3(xy, 5.0f);
        mat2 m2 = mat2.mat2(1.0f, 2.0f, 3.0f, 4.0f);
        mat3 m3 = mat3.mat3(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f);
        vec2 a = vec2.mul(xy, m2);
        vec2 b = vec2.mul(m2, xy);
        vec3 c = vec3.mul(xyz, m3);
        vec3 d = vec3.mul(m3, xyz);
        vec2 e = vec2.round(vec2.vec2(-1.5f, 2.5f));
        vec3 f = vec3.round(vec3.vec3(-2.5f, 3.5f, -4.5f));
        vec4 g = vec4.round(vec4.vec4(-3.5f, 4.5f, -5.5f, 6.5f));
        output.array(0, a.x());
        output.array(1, a.y());
        output.array(2, b.x());
        output.array(3, b.y());
        output.array(4, c.x());
        output.array(5, c.y());
        output.array(6, c.z());
        output.array(7, d.x());
        output.array(8, d.y());
        output.array(9, d.z());
        output.array(10, e.x());
        output.array(11, e.y());
        output.array(12, f.x());
        output.array(13, f.y());
        output.array(14, f.z());
        output.array(15, g.x());
        output.array(16, g.y());
        output.array(17, g.z());
        output.array(18, g.w());
        output.array(19, output.array(19) * output.array(20) - 1.0f);
    }

    @Reflect
    private static void runShaderVectorHelpers(ComputeContext cc, F32Array output) {
        cc.dispatchKernel(NDRange.of1D(1), () -> shaderVectorHelpers(output));
    }

    @HatTest
    @Reflect
    public static void testShaderVectorHelpers() {
        var accelerator = accelerator();
        var output = F32Array.create(accelerator, 21);
        // The intermediate product rounds to one before the subtraction in Java.
        output.array(19, 1.0f + 0x1.0p-23f);
        output.array(20, 1.0f - 0x1.0p-23f);
        accelerator.compute(cc -> runShaderVectorHelpers(cc, output));
        float[] expected = {-4, -6, -7, -8, 11, 23, 35, 25, 29, 33, -1, 3, -2, 4, -4, -3, 5, -5, 7, 0};
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], output.array(i), 0.0f);
        }
    }

    @Reflect
    private static void shaderMath(@MappableIface.RO Uniforms input, @MappableIface.RW F32Array output) {
        float x = input.fragColor().x();
        float y = input.fragColor().y();
        float z = input.fragColor().z();
        float w = input.fragColor().w();
        var a = vec2.vec2(x, y);
        var b = vec3.vec3(a, z);
        var c = vec4.vec4(b, w);
        output.array(0, vec2.dot(a, a));
        output.array(1, vec3.dot(b, b));
        output.array(2, vec4.dot(c, c));
        output.array(3, vec2.length(a));
        output.array(4, vec3.length(b));
        output.array(5, vec4.length(c));
        output.array(6, vec2.normalize(a).x());
        output.array(7, vec3.normalize(b).z());
        output.array(8, vec4.normalize(c).w());
        output.array(9, vec3.normalize(vec3.vec3(w - w)).x());
        output.array(10, F32.mix(x, y, z));
        output.array(11, vec2.mix(a, vec2.vec2(y, x), z).y());
        output.array(12, vec2.mix(a, vec2.vec2(y, x), vec2.vec2(z, w)).x());
        output.array(13, F32.smoothstep(y, x, z));
        output.array(14, F32.smoothstep(w, w, w));
        output.array(15, vec2.smoothstep(vec2.vec2(y, w), vec2.vec2(x, w), vec2.vec2(z, w)).y());
        output.array(16, F32.powr(w - w, z));
        output.array(17, F32.powr(x / x, z));
        output.array(18, F32.powr(x / y, 0.65f));
        output.array(19, F32.powr(x / y, z));
    }

    @Reflect
    private static void runShaderMath(ComputeContext cc, Uniforms input, F32Array output) {
        cc.dispatchKernel(NDRange.of1D(1), () -> shaderMath(input, output));
    }

    @HatTest
    @Reflect
    public static void testShaderMath() {
        var accelerator = accelerator();
        var input = Uniforms.create(accelerator);
        input.fragColor().x(2.0f);
        input.fragColor().y(4.0f);
        input.fragColor().z(2.5f);
        input.fragColor().w(-3.0f);
        var expected = F32Array.create(accelerator, 20);
        var output = F32Array.create(accelerator, expected.length());
        shaderMath(input, expected);
        accelerator.compute(cc -> runShaderMath(cc, input, output));
        for (int i = 0; i < expected.length(); i++) {
            if (Float.isNaN(expected.array(i))) {
                assertTrue(Float.isNaN(output.array(i)));
            } else {
                assertEquals(expected.array(i), output.array(i), 0.000001f);
            }
        }
    }

    @Reflect
    private static void floatBits(@MappableIface.RO F32Array floats, @MappableIface.RO S32Array ints,
                                  @MappableIface.RW S32Array bits, @MappableIface.RW F32Array values) {
        int i = GIX();
        bits.array(i, F32.toRawIntBits(floats.array(i)));
        values.array(i, F32.fromIntBits(ints.array(i)));
    }

    @Reflect
    private static void runFloatBits(ComputeContext cc, F32Array floats, S32Array ints, S32Array bits,
                                     F32Array values) {
        cc.dispatchKernel(NDRange.of1D(ints.length()), () -> floatBits(floats, ints, bits, values));
    }

    @HatTest
    @Reflect
    public static void testFloatBits() {
        int[] patterns = {0, 0x8000_0000, 0x0000_0001, 0x0080_0000, 0x3f80_0000, 0xbf00_0000,
                0x7f7f_ffff, 0x7f80_0000, 0xff80_0000, 0x7fc1_2345};
        var accelerator = accelerator();
        var floats = F32Array.create(accelerator, patterns.length);
        var ints = S32Array.create(accelerator, patterns.length);
        var bits = S32Array.create(accelerator, patterns.length);
        var values = F32Array.create(accelerator, patterns.length);
        for (int i = 0; i < patterns.length; i++) {
            floats.array(i, Float.intBitsToFloat(patterns[i]));
            ints.array(i, patterns[i]);
            assertEquals(patterns[i], F32.toRawIntBits(floats.array(i)));
            assertEquals(patterns[i], Float.floatToRawIntBits(F32.fromIntBits(patterns[i])));
        }
        accelerator.compute(cc -> runFloatBits(cc, floats, ints, bits, values));
        for (int i = 0; i < patterns.length; i++) {
            assertEquals(patterns[i], bits.array(i));
            assertEquals(patterns[i], Float.floatToRawIntBits(values.array(i)));
        }
    }

    @Reflect
    private static void simdGroupHalf(F16Array left, F16Array right, F32Array output, int inner) {
        int row = GIY() * 8;
        int col = GIX() / WRS() * 8;
        var shape = Tensor.shape(8, 8, 8);
        Tensor accumulator = Tensor.zeros(shape, float.class);
        for (int k = 0; k < inner; k += 8) {
            Tensor a = Tensor.loadF16(left, row, k, inner, shape);
            Tensor b = Tensor.loadF16(right, k, col, 24, shape, Tensor.ofRowMajor());
            accumulator = Tensor.mma(a, b, accumulator);
        }
        Tensor.store(output, row, col, accumulator, 24);
    }

    @Reflect
    private static void runSimdGroupHalf(ComputeContext cc, F16Array left, F16Array right, F32Array output,
                                         int inner, NDRange range) {
        cc.dispatchKernel(range, () -> simdGroupHalf(left, right, output, inner));
    }

    @HatTest
    @Reflect
    public static void testSimdGroupHalf() {
        var accelerator = accelerator();
        var left = F16Array.create(accelerator, 16 * 16);
        var right = F16Array.create(accelerator, 16 * 24);
        var output = F32Array.create(accelerator, 16 * 24 + 1);
        for (int i = 0; i < left.length(); i++) {
            left.array(i).value(F16.of((i % 7 - 3) * 0.125f).value());
        }
        for (int i = 0; i < right.length(); i++) {
            right.array(i).value(F16.of((i % 11 - 5) * 0.25f).value());
        }
        output.array(16 * 24, 321.0f);
        var range = NDRange.NDRange2D.of(NDRange.Global2D.of(24, 16), NDRange.Local2D.of(64, 2),
                NDRange.Tile2D.of(8, 8), NDRange.Warp2D.of(true, false));
        var blockedRange = NDRange.NDRange2D.of(NDRange.Global2D.of(96, 32), NDRange.Local2D.of(64, 2),
                NDRange.Tile2D.of(32, 16), NDRange.Warp2D.of(true, false));
        int inner = 16;

        for (var dispatchRange : List.of(range, blockedRange)) {
            for (int i = 0; i < 16 * 24; i++) {
                output.array(i, Float.NaN);
            }
            accelerator.compute(cc -> runSimdGroupHalf(cc, left, right, output, inner, dispatchRange));

            for (int row = 0; row < 16; row++) {
                for (int col = 0; col < 24; col++) {
                    float expected = 0.0f;
                    for (int k = 0; k < 16; k++) {
                        expected += F16.f16ToFloat(left.array(row * 16 + k))
                                * F16.f16ToFloat(right.array(k * 24 + col));
                    }
                    assertEquals(expected, output.array(row * 24 + col), 0.0f);
                }
            }
            assertEquals(321.0f, output.array(16 * 24), 0.0f);
        }
    }

    @Reflect
    private static void simdGroupBFloat(BF16Array left, BF16Array right, F32ArrayPadded output, int inner) {
        int row = GIY() * 8;
        int col = GIX() / WRS() * 8;
        var shape = Tensor.shape(8, 8, 8);
        Tensor accumulator = Tensor.create(shape, float.class);
        Tensor.fill(accumulator, 0x1.01p-2f);
        var columnMajor = Tensor.ofColumnMajor();
        for (int k = 0; k < inner; k += 8) {
            Tensor a = Tensor.loadBF16(left, row + 1, k, 20, shape, columnMajor);
            Tensor b = Tensor.loadBF16(right, k, col + 2, 20, shape);
            accumulator = Tensor.mma(a, b, accumulator);
        }
        Tensor.store(output, row + 1, col, accumulator, 20, columnMajor);
    }

    @Reflect
    private static void runSimdGroupBFloat(ComputeContext cc, BF16Array left, BF16Array right,
                                           F32ArrayPadded output, int inner) {
        var range = NDRange.NDRange2D.of(NDRange.Global2D.of(16, 16), NDRange.Local2D.of(32, 1),
                NDRange.Tile2D.of(8, 8), NDRange.Warp2D.of(true, false));
        cc.dispatchKernel(range, () -> simdGroupBFloat(left, right, output, inner));
    }

    @HatTest
    @Reflect
    public static void testSimdGroupBFloat() {
        var accelerator = accelerator();
        int inner = 24;
        var left = BF16Array.create(accelerator, 20 * inner);
        var right = BF16Array.create(accelerator, inner * 20);
        var output = F32ArrayPadded.create(accelerator, 16 * 20);
        var shape = Tensor.shape(8, 8, 8);
        assertTrue(Tensor.loadBF16(right, 0, 0, 20, shape).equals(new Tensor(shape, BF16.class)));
        assertTrue(Tensor.loadBF16(left, 1, 0, 20, shape, Tensor.ofColumnMajor()).equals(new Tensor(shape, BF16.class)));
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < left.length(); i++) {
                left.array(i).value(BF16.of(((i + pass) % 17 - 8) * 0.25f).value());
                right.array(i).value(BF16.of(((i + pass) % 13 - 6) * 0.5f).value());
            }
            for (int i = 0; i < output.length(); i++) {
                output.array(i, 123.0f);
            }

            accelerator.compute(cc -> runSimdGroupBFloat(cc, left, right, output, inner));

            for (int col = 0; col < 16; col++) {
                for (int row = 0; row < 20; row++) {
                    float expected = 123.0f;
                    if (row >= 1 && row <= 16) {
                        expected = 0x1.01p-2f;
                        for (int k = 0; k < inner; k++) {
                            expected += BF16.bfloat162float(left.array(k * 20 + row))
                                    * BF16.bfloat162float(right.array(k * 20 + col + 2));
                        }
                    }
                    assertEquals(expected, output.array(col * 20 + row), 0.0f);
                }
            }
        }
    }

    @HatTest
    @Reflect
    public static void testSimdGroupRejectsIncompleteGroups() {
        var accelerator = accelerator();
        var left = F16Array.create(accelerator, 16 * 16);
        var right = F16Array.create(accelerator, 16 * 24);
        var output = F32Array.create(accelerator, 16 * 24);
        int inner = 16;
        var range = NDRange.NDRange2D.of(NDRange.Global2D.of(24, 16), NDRange.Local2D.of(16, 2),
                NDRange.Tile2D.of(8, 8), NDRange.Warp2D.of(true, false));
        try {
            accelerator.compute(cc -> runSimdGroupHalf(cc, left, right, output, inner, range));
            throw new AssertionError("Metal accepted a partial SIMD group for tensor arithmetic");
        } catch (RuntimeException expected) {
            checkFailure(expected, IllegalArgumentException.class, "complete SIMD groups");
        }
    }

    @Reflect
    private static void unsupportedSimdGroupShape(F32Array output) {
        var shape = Tensor.shape(16, 16, 16);
        Tensor accumulator = Tensor.zeros(shape, float.class);
        Tensor.store(output, 0, 0, accumulator, 16);
    }

    @Reflect
    private static void runUnsupportedSimdGroupShape(ComputeContext cc, F32Array output) {
        var range = NDRange.NDRange2D.of(NDRange.Global2D.of(16, 16), NDRange.Local2D.of(32, 1),
                NDRange.Tile2D.of(8, 8), NDRange.Warp2D.of(true, false));
        cc.dispatchKernel(range, () -> unsupportedSimdGroupShape(output));
    }

    @HatTest
    @Reflect
    public static void testSimdGroupRejectsLargerFragments() {
        var accelerator = accelerator();
        var output = F32Array.create(accelerator, 16 * 16);
        try {
            accelerator.compute(cc -> runUnsupportedSimdGroupShape(cc, output));
            throw new AssertionError("Metal accepted a tensor shape larger than its SIMD-group fragment");
        } catch (RuntimeException expected) {
            checkFailure(expected, UnsupportedOperationException.class, "shape(8, 8, 8)");
        }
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
    private static void bfloatConversions(F32Array input, BF16Array raw, BF16Array rounded,
                                          F32Array widened, S32Array signedBits) {
        int i = GIX();
        BF16 converted = BF16.float2bfloat16(input.array(i));
        BF16 fromBits = BF16.of(raw.array(i).value());
        rounded.array(i).value(converted.value());
        widened.array(i, BF16.bfloat162float(fromBits));
        signedBits.array(i, fromBits.value());
    }

    @Reflect
    private static void runBFloatConversions(ComputeContext cc, F32Array input, BF16Array raw,
                                             BF16Array rounded, F32Array widened, S32Array signedBits) {
        cc.dispatchKernel(NDRange.of1D(input.length()),
                () -> bfloatConversions(input, raw, rounded, widened, signedBits));
    }

    @HatTest
    @Reflect
    public static void testBFloatConversions() {
        var accelerator = accelerator();
        float[] samples = {0.0f, -0.0f, 0x1.01p0f, 0x1.03p0f, -0x1.01p0f, -0x1.03p0f,
                Float.intBitsToFloat(0x0001_8000), Float.MAX_VALUE, Float.POSITIVE_INFINITY,
                Float.NEGATIVE_INFINITY, Float.intBitsToFloat(0x7fc1_8000)};
        short[] encodings = {0, (short) 0x8000, 0x3f80, 0x3f81, (short) 0xbf80, (short) 0xbf81,
                1, 0x7f7f, 0x7f80, (short) 0xff80, 0x7fc1};
        var input = F32Array.create(accelerator, samples.length);
        var raw = BF16Array.create(accelerator, samples.length);
        var rounded = BF16Array.create(accelerator, samples.length);
        var widened = F32Array.create(accelerator, samples.length);
        var signedBits = S32Array.create(accelerator, samples.length);
        for (int i = 0; i < samples.length; i++) {
            input.array(i, samples[i]);
            raw.array(i).value(encodings[i]);
        }

        accelerator.compute(cc -> runBFloatConversions(cc, input, raw, rounded, widened, signedBits));

        for (int i = 0; i < samples.length; i++) {
            assertEquals(BF16.of(samples[i]).value(), rounded.array(i).value());
            assertEquals(encodings[i], signedBits.array(i));
            assertEquals(encodings[i] << 16, Float.floatToRawIntBits(widened.array(i)));
        }
    }

    @Reflect
    private static void bfloatArithmetic(BF16Array input, BF16Array output, F32Array floats) {
        BF16 a = input.array(0);
        BF16 b = input.array(1);
        BF16 product = BF16.mul(a, a);
        BF16 sum = BF16.add(product, b);
        BF16 mixedLeft = BF16.mul(-0.75f, a);
        BF16 mixedRight = BF16.sub(a, floats.array(0));
        BF16 mixedAdd = BF16.add(a, floats.array(0));
        output.array(0).value(product.value());
        output.array(1).value(sum.value());
        output.array(2).value(mixedLeft.value());
        output.array(3).value(mixedRight.value());
        output.array(4).value(mixedAdd.value());
        floats.array(1, BF16.bfloat162float(BF16.add(BF16.of(0.5f), a)));
        output.array(5).value(BF16.div(a, b).value());
    }

    @Reflect
    private static void runBFloatArithmetic(ComputeContext cc, BF16Array input, BF16Array output,
                                            F32Array floats) {
        cc.dispatchKernel(NDRange.of1D(1), () -> bfloatArithmetic(input, output, floats));
    }

    @HatTest
    @Reflect
    public static void testBFloatArithmetic() {
        var accelerator = accelerator();
        var input = BF16Array.create(accelerator, 2);
        var output = BF16Array.create(accelerator, 6);
        var floats = F32Array.create(accelerator, 2);
        // The separate rounded product and add cancel, while a fused operation does not.
        BF16 a = BF16.of(1.5f + 0x1.0p-7f);
        BF16 b = BF16.of(-2.28125f);
        input.array(0).value(a.value());
        input.array(1).value(b.value());
        floats.array(0, 0.75f);

        accelerator.compute(cc -> runBFloatArithmetic(cc, input, output, floats));

        BF16 product = BF16.mul(a, a);
        assertEquals(product.value(), output.array(0).value());
        assertEquals(BF16.add(product, b).value(), output.array(1).value());
        assertEquals(BF16.mul(-0.75f, a).value(), output.array(2).value());
        assertEquals(BF16.sub(a, 0.75f).value(), output.array(3).value());
        assertEquals(BF16.add(a, 0.75f).value(), output.array(4).value());
        assertEquals(BF16.bfloat162float(BF16.add(BF16.of(0.5f), a)), floats.array(1), 0.0f);
        assertEquals(BF16.div(a, b).value(), output.array(5).value());
    }

    @Reflect
    private static void bfloatArithmeticEdges(BF16Array left, BF16Array right, BF16Array output) {
        int i = GIX();
        output.array(3 * i).value(BF16.add(left.array(i), right.array(i)).value());
        output.array(3 * i + 1).value(BF16.sub(left.array(i), right.array(i)).value());
        output.array(3 * i + 2).value(BF16.mul(left.array(i), right.array(i)).value());
    }

    @Reflect
    private static void runBFloatArithmeticEdges(ComputeContext cc, BF16Array left, BF16Array right,
                                                 BF16Array output) {
        cc.dispatchKernel(NDRange.of1D(left.length()), () -> bfloatArithmeticEdges(left, right, output));
    }

    @HatTest
    @Reflect
    public static void testBFloatArithmeticEdges() {
        var accelerator = accelerator();
        // Halfway rounding in each direction, exponent limits, infinities, NaNs, and signed zeros.
        short[] leftBits = {0x3f80, 0x3f81, 0x0080, 0x7f7f, (short) 0xff7f, 0x7f80,
                0x7fc1, 0, (short) 0x8000, (short) 0x8000};
        short[] rightBits = {0x3b80, 0x3b80, 0x4000, 0x7f7f, (short) 0xff7f, 0,
                0x3f80, (short) 0xff80, (short) 0x8000, 0};
        var left = BF16Array.create(accelerator, leftBits.length);
        var right = BF16Array.create(accelerator, rightBits.length);
        var output = BF16Array.create(accelerator, 3 * leftBits.length);
        for (int i = 0; i < leftBits.length; i++) {
            left.array(i).value(leftBits[i]);
            right.array(i).value(rightBits[i]);
        }

        accelerator.compute(cc -> runBFloatArithmeticEdges(cc, left, right, output));

        for (int i = 0; i < leftBits.length; i++) {
            BF16 a = BF16.of(leftBits[i]);
            BF16 b = BF16.of(rightBits[i]);
            BF16[] expected = {BF16.add(a, b), BF16.sub(a, b), BF16.mul(a, b)};
            for (int op = 0; op < expected.length; op++) {
                BF16 actual = output.array(3 * i + op);
                if (Float.isNaN(BF16.bfloat162float(expected[op]))) {
                    assertTrue(Float.isNaN(BF16.bfloat162float(actual)));
                } else {
                    assertEquals(expected[op].value(), actual.value());
                }
            }
        }
    }

    @Reflect
    private static void bfloatMemory(BF16Array input, F32Array output) {
        var shared = TestBFloat16Type.LocalArray.createLocal();
        var local = TestBFloat16Type.PrivateArray.createPrivate();
        BF16 value = input.array(LIX());
        shared.array(LIX()).value(value.value());
        local.array(0).value(value.value());
        barrier();
        output.array(LIX(), BF16.bfloat162float(shared.array(1 - LIX())));
        output.array(2 + LIX(), BF16.bfloat162float(local.array(0)));
        BF16 sum = BF16.add(shared.array(1 - LIX()), local.array(0));
        output.array(4 + LIX(), BF16.bfloat162float(sum));
    }

    @Reflect
    private static void runBFloatMemory(ComputeContext cc, BF16Array input, F32Array output) {
        cc.dispatchKernel(NDRange.of1D(2, 2), () -> bfloatMemory(input, output));
    }

    @HatTest
    @Reflect
    public static void testBFloatMemory() {
        var accelerator = accelerator();
        var input = BF16Array.create(accelerator, 2);
        var output = F32Array.create(accelerator, 6);
        input.array(0).value(BF16.of(-3.25f).value());
        input.array(1).value(BF16.of(1024.0f).value());

        accelerator.compute(cc -> runBFloatMemory(cc, input, output));

        assertEquals(1024.0f, output.array(0), 0.0f);
        assertEquals(-3.25f, output.array(1), 0.0f);
        assertEquals(-3.25f, output.array(2), 0.0f);
        assertEquals(1024.0f, output.array(3), 0.0f);
        assertEquals(1020.0f, output.array(4), 0.0f);
        assertEquals(1020.0f, output.array(5), 0.0f);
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
