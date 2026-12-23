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
package shade.shaders;

import hat.Accelerator;
import hat.Accelerator.Compute;
import hat.ComputeContext;
import hat.NDRange;
import hat.backend.Backend;
import hat.buffer.F32Array;
import hat.buffer.Uniforms;
import hat.types.F32;
import hat.types.vec2;
import hat.types.vec3;
import hat.types.vec4;
import jdk.incubator.code.Reflect;
import optkl.ifacemapper.MappableIface;
import shade.Main;

import java.lang.invoke.MethodHandles;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.IntStream;

import static hat.KernelContext.GIX;

public class ShadeChecks {
    private static final float TOLERANCE = 0.005f;

    @FunctionalInterface
    private interface Shader {
        vec4 pixel(Uniforms uniforms, vec4 color, vec2 coordinates);
    }

    @FunctionalInterface
    private interface Dispatch {
        void run(Accelerator accelerator, Uniforms uniforms, F32Array output, int width, int height);
    }

    private record Fixture(Class<?> entryPoint, Shader shader, Dispatch dispatch, boolean invertY) { }

    private record RgbErrors(int mismatches, float maxError) { }

    private static Accelerator accelerator(Class<?> shader) throws IllegalAccessException {
        var accelerator = new Accelerator(MethodHandles.privateLookupIn(shader, MethodHandles.lookup()), Backend.FIRST);
        if (!accelerator.backend.getName().equals("hat.backend.ffi.MetalBackend")) {
            throw new IllegalStateException("Shade checks require the Metal backend");
        }
        return accelerator;
    }

    private static void check(Fixture fixture, int width, int height, float time, List<String> failures)
            throws IllegalAccessException {
        var accelerator = accelerator(fixture.entryPoint());
        var uniforms = Uniforms.create(accelerator);
        uniforms.iResolution().x(width);
        uniforms.iResolution().y(height);
        uniforms.iResolution().z(1);
        uniforms.iMouse().x(fixture.invertY() ? 12 : 48);
        uniforms.iMouse().y(fixture.invertY() ? 13 : 54);
        uniforms.iTime(time);
        uniforms.iFrame(1);
        var output = F32Array.create(accelerator, 3 * width * height);
        fixture.dispatch().run(accelerator, uniforms, output, width, height);
        float[] actual = new float[output.length()];
        output.copyTo(actual);

        String workload = fixture.entryPoint().getSimpleName() + " " + width + "x" + height + " at " + time;
        var rows = IntStream.range(0, height);
        if (width >= 512 && height >= 512) {
            rows = rows.parallel();
        }
        var errors = rows.mapToObj(y -> {
            int mismatches = 0;
            float maxError = 0.0f;
            int fragmentY = fixture.invertY() ? height - y : y;
            for (int x = 0; x < width; x++) {
                var color = fixture.shader().pixel(uniforms, vec4.vec4(0.0f), vec2.vec2(x, fragmentY));
                float[] expected = {color.x(), color.y(), color.z()};
                for (int lane = 0; lane < expected.length; lane++) {
                    float error = Math.abs(expected[lane] - actual[3 * (y * width + x) + lane]);
                    if (!(error <= TOLERANCE)) {
                        mismatches++;
                    }
                    if (Float.isFinite(error)) {
                        maxError = Math.max(maxError, error);
                    }
                }
            }
            return new RgbErrors(mismatches, maxError);
        }).reduce(new RgbErrors(0, 0.0f), (left, right) ->
                new RgbErrors(left.mismatches() + right.mismatches(), Math.max(left.maxError(), right.maxError())));
        if (errors.mismatches() == 0) {
            IO.println(workload + " matched Java, maximum error " + errors.maxError());
        } else {
            failures.add(workload + " had " + errors.mismatches() + " RGB mismatches, maximum finite error "
                    + errors.maxError());
        }
    }

    private static void checkHashTrigonometry() {
        float[] angles = {-1024.0f, -32.58f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 27.69f, 1024.0f};
        for (float angle : angles) {
            float sineError = Math.abs((float) Math.sin(angle) - ShaderMath.hashTrig(angle, 0));
            float cosineError = Math.abs((float) Math.cos(angle) - ShaderMath.hashTrig(angle, 1));
            if (!(sineError <= 0.000001f && cosineError <= 0.000001f)) {
                throw new AssertionError("Shader hash trigonometry differs at angle " + angle);
            }
        }
    }

    @Reflect
    private static void seaScapeHashKernel(@MappableIface.RO F32Array coordinates,
                                           @MappableIface.RW F32Array output) {
        int i = GIX();
        output.array(i, SeaScapeShader.hash(vec2.vec2(coordinates.array(2 * i), coordinates.array(2 * i + 1))));
    }

    @Reflect
    private static void dispatchSeaScapeHash(ComputeContext cc, F32Array coordinates, F32Array output) {
        cc.dispatchKernel(NDRange.of1D(output.length()), () -> seaScapeHashKernel(coordinates, output));
    }

    private static void checkSeaScapeHash() throws IllegalAccessException {
        float[] coordinates = {0, 0, 1, 0, 0, 1, -1, 1, 19431242, -857339, -0x1.0p31f, 0x1.fffffep30f};
        float[] expected = {0.0f, 0x1.eb564p-2f, 0x1.8d50f8p-1f, 0x1.ccd2cp-4f, 0x1.881434p-1f, 0x1.25b04p-1f};
        var accelerator = accelerator(ShadeChecks.class);
        var input = F32Array.create(accelerator, coordinates.length);
        var output = F32Array.create(accelerator, expected.length);
        input.copyFrom(coordinates);
        accelerator.compute((@Reflect Compute) cc -> dispatchSeaScapeHash(cc, input, output));
        for (int i = 0; i < expected.length; i++) {
            var point = vec2.vec2(coordinates[2 * i], coordinates[2 * i + 1]);
            float java = SeaScapeShader.hash(point);
            float metal = output.array(i);
            if (java != expected[i] || metal != expected[i]) {
                throw new AssertionError("SeaScape hash at " + point + " expected " + expected[i]
                        + ", Java " + java + ", Metal " + metal);
            }
        }
    }

    @Reflect
    private static void seaScapeTrigKernel(@MappableIface.RO Uniforms uniforms, @MappableIface.RO F32Array angles,
                                           @MappableIface.RW F32Array output) {
        int i = GIX();
        // Use the same Metal floating-point mode as the SeaScape shader.
        float angle = angles.array(i) + uniforms.iTime();
        var trig = SeaScapeShader.stableSinCos(angle);
        output.array(3 * i, trig.x());
        output.array(3 * i + 1, trig.y());
        output.array(3 * i + 2, SeaScapeShader.waveComponent(angle));
    }

    @Reflect
    private static void dispatchSeaScapeTrig(ComputeContext cc, Uniforms uniforms, F32Array angles, F32Array output) {
        cc.dispatchKernel(NDRange.of1D(angles.length()), () -> seaScapeTrigKernel(uniforms, angles, output));
    }

    private static void checkSeaScapeTrig() throws IllegalAccessException {
        float[] angles = {-0x1.0p21f, -0x1.0p20f, -262144.125f, -8192.0f, -4097.0f, -4096.0f,
                -4.7f, -2.37f, -0.78f, 0.0f, 0.4575f, 0.78f, 1.57f, 2.37f, 3.14f, 4.7f,
                4096.0f, 4097.0f, 8192.0f, 262144.125f, 0x1.0p20f, 0x1.0p21f};
        var accelerator = accelerator(ShadeChecks.class);
        var uniforms = Uniforms.create(accelerator);
        uniforms.iTime(0.0f);
        var input = F32Array.create(accelerator, angles.length);
        var output = F32Array.create(accelerator, 3 * angles.length);
        input.copyFrom(angles);
        accelerator.compute((@Reflect Compute) cc -> dispatchSeaScapeTrig(cc, uniforms, input, output));
        for (int i = 0; i < angles.length; i++) {
            float angle = angles[i];
            var java = SeaScapeShader.stableSinCos(angle);
            float metalSin = output.array(3 * i);
            float metalCos = output.array(3 * i + 1);
            float sin = (float) Math.sin(angle);
            float cos = (float) Math.cos(angle);
            float tolerance = 0.000001f;
            if (!(Math.abs(java.x() - sin) <= tolerance && Math.abs(java.y() - cos) <= tolerance
                    && Math.abs(metalSin - sin) <= tolerance && Math.abs(metalCos - cos) <= tolerance)) {
                throw new AssertionError("SeaScape trigonometry at angle " + angle + " expected (" + sin + ", " + cos
                        + "), Java (" + java.x() + ", " + java.y() + "), Metal (" + metalSin + ", " + metalCos + ")");
            }
            if (Math.abs(angle) <= 0x1.0p20f && (java.x() != metalSin || java.y() != metalCos)) {
                throw new AssertionError("SeaScape Java and Metal trigonometry differ at angle " + angle);
            }
            float javaCrest = 1.0f - Math.abs(java.x());
            float metalCrest = 1.0f - Math.abs(metalSin);
            float javaWave = F32.mix(javaCrest, Math.abs(java.y()), javaCrest);
            float metalWave = F32.mix(metalCrest, Math.abs(metalCos), metalCrest);
            if (SeaScapeShader.waveComponent(angle) != javaWave || output.array(3 * i + 2) != metalWave) {
                throw new AssertionError("SeaScape wave component differs at angle " + angle);
            }
        }
    }

    @Reflect
    private static void seaScapePowerKernel(@MappableIface.RO Uniforms uniforms, @MappableIface.RO F32Array inputs,
                                            @MappableIface.RW F32Array output) {
        int i = GIX();
        // Select the same Metal floating-point mode as the SeaScape shader.
        float base = inputs.array(2 * i) + uniforms.iTime();
        float exponent = inputs.array(2 * i + 1);
        output.array(2 * i, SeaScapeShader.wavePower(base, exponent));
        output.array(2 * i + 1, SeaScapeShader.wavePowerWithLog(base, exponent, true));
    }

    @Reflect
    private static void dispatchSeaScapePower(ComputeContext cc, Uniforms uniforms, F32Array inputs, F32Array output) {
        cc.dispatchKernel(NDRange.of1D(output.length() / 2), () -> seaScapePowerKernel(uniforms, inputs, output));
    }

    private static void checkSeaScapePower() throws IllegalAccessException {
        float[] bases = {0.0f, 0x1.0p-60f, 0x1.0p-56f, 0x1.0p-48f, 0x1.0p-24f, 0.000123f, 0.02357f,
                0.0625f, 0.125f, 0.25001f, 0.499897f, 0.5f, 0.70710677f, 0.90007f, 0.99999f, 1.0f};
        float[] powers = {0.65f, 2.2288f, 2.536f, 2.92f, 3.4f, 4.0f};
        int count = bases.length * powers.length;
        var accelerator = accelerator(ShadeChecks.class);
        var uniforms = Uniforms.create(accelerator);
        uniforms.iTime(0.0f);
        var input = F32Array.create(accelerator, 2 * count);
        var output = F32Array.create(accelerator, 2 * count);
        for (int i = 0; i < count; i++) {
            input.array(2 * i, bases[i / powers.length]);
            input.array(2 * i + 1, powers[i % powers.length]);
        }
        accelerator.compute((@Reflect Compute) cc -> dispatchSeaScapePower(cc, uniforms, input, output));
        for (int i = 0; i < count; i++) {
            float base = bases[i / powers.length];
            float exponent = powers[i % powers.length];
            float expected = (float) Math.pow(base, exponent);
            float java = SeaScapeShader.wavePower(base, exponent);
            float metal = output.array(2 * i);
            if (!(Math.abs(java - expected) <= 0.0000002f) || java != metal) {
                throw new AssertionError("SeaScape wave power " + base + "^" + exponent + " expected "
                        + expected + ", Java " + java + ", Metal " + metal);
            }
            float offset = SeaScapeShader.wavePowerWithLog(base, exponent, true);
            float metalOffset = output.array(2 * i + 1);
            if (!(Math.abs(offset - expected) <= 0.0000002f) || offset != metalOffset) {
                throw new AssertionError("SeaScape offset wave power " + base + "^" + exponent + " expected "
                        + expected + ", Java " + offset + ", Metal " + metalOffset);
            }
        }
    }

    private static void checkSeaScapeVector(String label, vec3 actual, vec3 expected) {
        checkSeaScapeVector(label, actual, expected, 0.000001f);
    }

    private static void checkSeaScapeVector(String label, vec3 actual, vec3 expected, float tolerance) {
        if (!(Math.abs(actual.x() - expected.x()) <= tolerance && Math.abs(actual.y() - expected.y()) <= tolerance
                && Math.abs(actual.z() - expected.z()) <= tolerance)) {
            throw new AssertionError(label + " expected " + expected + ", got " + actual);
        }
    }

    private static void checkSeaScapeRays() {
        // Golden ray and sample values from the uncached shader.
        float frame = 1.125f;
        float time = frame * 0.3f + 12 * 0.01f;
        var rotation = SeaScapeShader.cameraRotation(time);
        checkSeaScapeVector("SeaScape camera X", vec3.mul(vec3.vec3(1, 0, 0), rotation),
                vec3.vec3(0x1.d185a2p-1f, -0x1.73139p-4f, 0x1.e42f92p-2f));
        checkSeaScapeVector("SeaScape camera Y", vec3.mul(vec3.vec3(0, 1, 0), rotation),
                vec3.vec3(0x1.045ec2p-2f, 0x1.d7999ep-1f, -0x1.2dec1p-2f));
        checkSeaScapeVector("SeaScape camera Z", vec3.mul(vec3.vec3(0, 0, 1), rotation),
                vec3.vec3(-0x1.a2a0c6p-2f, 0x1.83bdd2p-2f, 0x1.a9246p-1f));

        var origin = vec3.vec3(0.0f, 3.5f, time * 5.0f);
        float originResidual = SeaScapeShader.map(frame, origin);
        checkSeaScapeVector("SeaScape ray hit", SeaScapeShader.heightMapTracingVec3(frame, origin, vec3.vec3(0, -1, 0),
                vec3.vec3(0)), vec3.vec3(0.0f, 0x1.4b499p-1f, origin.z()));
        checkSeaScapeVector("SeaScape ray miss", SeaScapeShader.heightMapTracingVec3(frame, origin, vec3.vec3(0, 1, 0),
                vec3.vec3(0)), vec3.vec3(0.0f, 1003.5f, origin.z()));

        var resolution = vec2.vec2(512);
        // The water samples use the offset polynomial. Keep their reference colors.
        checkSeaScapeVector("SeaScape water", SeaScapeShader.samplePixel(resolution, frame, vec2.vec2(256, 200),
                origin, rotation, originResidual), vec3.vec3(0x1.66935ap-4f, 0x1.ba012p-3f, 0x1.663e64p-2f), 0.00005f);
        checkSeaScapeVector("SeaScape horizon", SeaScapeShader.samplePixel(resolution, frame, vec2.vec2(256, 440),
                origin, rotation, originResidual), vec3.vec3(0x1.e02838p-2f, 0x1.300cb4p-1f, 0x1.62f3f8p-1f), 0.00005f);
        checkSeaScapeVector("SeaScape sky", SeaScapeShader.samplePixel(resolution, frame, vec2.vec2(256, 500),
                origin, rotation, originResidual), vec3.vec3(0x1.385cfcp-1f, 0x1.a36e84p-1f, 0x1.f9b156p-1f));
    }

    private static void checkSeaScapeWaveCase(float frame, vec3 point, float epsilon, float coarseResidual,
                                            float detailedResidual, vec3 normal) {
        float waveTime = SeaScapeShader.SEA_TIME(frame);
        float coarse = SeaScapeShader.waveHeight(waveTime, point, 0.0f, 0, SeaScapeShader.ITER_GEOMETRY);
        float full = SeaScapeShader.waveHeight(waveTime, point, 0.0f, 0, SeaScapeShader.ITER_FRAGMENT);
        float resumed = SeaScapeShader.waveHeight(waveTime, point, coarse, SeaScapeShader.ITER_GEOMETRY,
                SeaScapeShader.ITER_FRAGMENT);
        if (point.y() - coarse != coarseResidual || point.y() - full != detailedResidual
                || Float.floatToRawIntBits(resumed) != Float.floatToRawIntBits(full)) {
            throw new AssertionError("SeaScape carried wave height differs at time " + frame + " and point " + point);
        }
        checkSeaScapeVector("SeaScape normal at time " + frame,
                SeaScapeShader.normalFromCenter(waveTime, point, epsilon, point.y() - resumed), normal);
    }

    private static void checkSeaScapeWaveReuse() {
        // Residuals and normals from the previous independent height maps.
        checkSeaScapeWaveCase(1.125f, vec3.vec3(0.75f, 0.6f, -3.2f), 0.015625f, 0x1.9408p-7f, 0x1.0f11p-8f,
                vec3.vec3(-0x1.0ee388p-4f, 0x1.ee4a96p-1f, 0x1.02407p-2f));
        checkSeaScapeWaveCase(7.0f, vec3.vec3(-121.3f, 0.3f, 66.75f), 0.25f, -0x1.a4d0fp-2f, -0x1.ad7b6p-2f,
                vec3.vec3(-0x1.5c38b6p-4f, 0x1.f8764ep-1f, -0x1.2fc56p-3f));
        checkSeaScapeWaveCase(5400.0f, vec3.vec3(1.25f, 0.5f, 8135.0f), 0.03125f, -0x1.b87f4p-5f, -0x1.fc646p-5f,
                vec3.vec3(-0x1.b58dacp-3f, 0x1.e4d9acp-1f, -0x1.eb8054p-3f));

        float frame = 1.125f;
        float waveTime = SeaScapeShader.SEA_TIME(frame);
        float time = frame * 0.3f + 12 * 0.01f;
        var origin = vec3.vec3(0.0f, 3.5f, time * 5.0f);
        float originResidual = SeaScapeShader.map(frame, origin);
        for (int direction : new int[]{-1, 1}) {
            var surface = SeaScapeShader.traceSurface(waveTime, origin, vec3.vec3(0, direction, 0), originResidual);
            var point = vec3.vec3(surface.x(), surface.y(), surface.z());
            float expectedY = direction < 0 ? 0x1.4b499p-1f : 1003.5f;
            checkSeaScapeVector("SeaScape traced position", point, vec3.vec3(0.0f, expectedY, origin.z()));
            float height = SeaScapeShader.waveHeight(waveTime, point, 0.0f, 0, SeaScapeShader.ITER_GEOMETRY);
            if (Float.floatToRawIntBits(surface.w()) != Float.floatToRawIntBits(height)) {
                throw new AssertionError("SeaScape trace carried an incorrect height for direction " + direction);
            }
        }
    }

    private static void checkSeaScapeOffsetMath() {
        vec2[] noisePoints = {vec2.vec2(-0.25f, 1.75f), vec2.vec2(4095.75f, -0.125f),
                vec2.vec2(-121.3f, 66.75f), vec2.vec2(0x1.0p24f, -0.5f)};
        float[] noiseValues = {0x1.c459f8p-1f, -0x1.15b792p-1f, 0x1.2a71p-1f, 0x1.e7abap-2f};
        for (int i = 0; i < noisePoints.length; i++) {
            var point = noisePoints[i];
            if (SeaScapeShader.noise(point.x(), point.y()) != noiseValues[i]) {
                throw new AssertionError("SeaScape scalar noise differs at " + point);
            }
        }

        float minMantissa = 0.70710677f;
        float maxMantissa = 2.0f * minMantissa;
        for (int i = 0; i <= 4096; i++) {
            float mantissa = minMantissa + (maxMantissa - minMantissa) * (i / 4096.0f);
            double expected = Math.log(mantissa) / Math.log(2.0);
            if (!(Math.abs(SeaScapeShader.offsetLog2(mantissa) - expected) <= 0.00000012)) {
                throw new AssertionError("SeaScape offset logarithm differs at mantissa " + mantissa);
            }
        }

        vec2[] coordinates = {vec2.vec2(0.125f, 0.375f), vec2.vec2(-1.0f, -0.75f),
                vec2.vec2(-4095.75f, 4096.25f), vec2.vec2(0x1.00001p20f, -0x1.00001p20f)};
        for (var uv : coordinates) {
            for (float choppy : new float[]{2.2288f, 4.0f}) {
                float reference = SeaScapeShader.sea_octave(uv, choppy);
                float offset = SeaScapeShader.waveOctave(uv.x(), uv.y(), choppy, true);
                if (!(Math.abs(offset - reference) <= 0.000001f)) {
                    throw new AssertionError("SeaScape offset octave differs at " + uv);
                }
            }
        }

        // Keep the FP32 results from the vector-based offset loop.
        checkSeaScapeOffsetHeights(1.125f, vec3.vec3(0.75f, 0.6f, -3.2f), 0.015625f,
                0x1.31a15ep-1f, 0x1.2efe12p-1f);
        checkSeaScapeOffsetHeights(7.0f, vec3.vec3(-121.3f, 0.3f, 66.75f), 0.25f,
                0x1.7b62bp-1f, 0x1.839c4p-1f);
        checkSeaScapeOffsetHeights(5400.0f, vec3.vec3(1.25f, 0.5f, 8135.0f), 0.03125f,
                0x1.236262p-1f, 0x1.23d452p-1f);
        checkSeaScapeVector("SeaScape normal from offset heights",
                SeaScapeShader.normalFromHeights(0.75f, 0.5f, 0.25f, vec2.vec2(0.75f, 1.0f)),
                vec3.vec3(-1.0f / 3.0f, 2.0f / 3.0f, -2.0f / 3.0f));
    }

    private static void checkSeaScapeOffsetHeights(float frame, vec3 point, float epsilon,
                                                   float expectedX, float expectedZ) {
        float waveTime = SeaScapeShader.SEA_TIME(frame);
        var x = vec3.vec3(point.x() + epsilon, point.y(), point.z());
        var z = vec3.vec3(point.x(), point.y(), point.z() + epsilon);
        float xReference = SeaScapeShader.waveHeight(waveTime, x, 0.0f, 0, SeaScapeShader.ITER_FRAGMENT);
        float zReference = SeaScapeShader.waveHeight(waveTime, z, 0.0f, 0, SeaScapeShader.ITER_FRAGMENT);
        var heights = SeaScapeShader.offsetWaveHeights(waveTime, point, epsilon);
        if (heights.x() != expectedX || heights.y() != expectedZ) {
            throw new AssertionError("SeaScape offset heights changed at time " + frame + " and point " + point
                    + ": expected (" + expectedX + ", " + expectedZ + "), got " + heights);
        }
        if (!(Math.abs(heights.x() - xReference) <= 0.000001f
                && Math.abs(heights.y() - zReference) <= 0.000001f)) {
            throw new AssertionError("SeaScape paired offset heights differ at time " + frame + " and point " + point);
        }
    }

    private static void checkSpiralPole() {
        var color = SpiralShader.createPixel(vec2.vec2(64.0f), 0.75f, vec2.vec2(0.0f), vec2.vec2(48.0f, 32.0f));
        if (color.x() != 0.0f || color.y() != 0.0f || color.z() != 0.0f || color.w() != 1.0f) {
            throw new AssertionError("Spiral inversion pole should render opaque black");
        }
    }

    public static void main(String[] args) throws IllegalAccessException {
        checkHashTrigonometry();
        checkSeaScapeHash();
        checkSeaScapeTrig();
        checkSeaScapePower();
        checkSeaScapeRays();
        checkSeaScapeWaveReuse();
        checkSeaScapeOffsetMath();
        checkSpiralPole();
        List<String> failures = new ArrayList<>();
        var main = new Fixture(Main.class, JuliaShader::mainImage, Main::update, false);
        check(main, 256, 256, 0.75f, failures);
        check(main, 192, 144, 1.125f, failures);

        var seaScape = new Fixture(SeaScapeShader.class, SeaScapeShader::mainImage,
                (acc, uniforms, output, width, height) ->
                        acc.compute((@Reflect Compute) cc -> SeaScapeShader.compute(cc, uniforms, output, width, height)),
                true);
        var shaders = List.of(
                new Fixture(JuliaShader.class, JuliaShader::mainImage, (acc, uniforms, output, width, height) ->
                        acc.compute((@Reflect Compute) cc -> JuliaShader.compute(cc, uniforms, output, width, height)), true),
                new Fixture(AcesShader.class, AcesShader::mainImage, (acc, uniforms, output, width, height) ->
                        acc.compute((@Reflect Compute) cc -> AcesShader.compute(cc, uniforms, output, width, height)), true),
                new Fixture(AnimShader.class, AnimShader::mainImage, (acc, uniforms, output, width, height) ->
                        acc.compute((@Reflect Compute) cc -> AnimShader.compute(cc, uniforms, output, width, height)), true),
                new Fixture(RandShader.class, RandShader::mainImage, (acc, uniforms, output, width, height) ->
                        acc.compute((@Reflect Compute) cc -> RandShader.compute(cc, uniforms, output, width, height)), true),
                seaScape,
                new Fixture(SpiralShader.class, SpiralShader::mainImage, (acc, uniforms, output, width, height) ->
                        acc.compute((@Reflect Compute) cc -> SpiralShader.compute(cc, uniforms, output, width, height)), true),
                new Fixture(TruchetShader.class, TruchetShader::mainImage, (acc, uniforms, output, width, height) ->
                        acc.compute((@Reflect Compute) cc -> TruchetShader.compute(cc, uniforms, output, width, height)), true),
                new Fixture(Truchet2Shader.class, Truchet2Shader::mainImage, (acc, uniforms, output, width, height) ->
                        acc.compute((@Reflect Compute) cc -> Truchet2Shader.compute(cc, uniforms, output, width, height)), true));
        for (var shader : shaders) {
            check(shader, 64, 64, 0.75f, failures);
            check(shader, 96, 72, 1.125f, failures);
        }
        // The larger frame exercises more shallow rays near the horizon.
        check(seaScape, 256, 256, 1.125f, failures);
        if (List.of(args).contains("--large-seascape")) {
            for (int size : new int[]{512, 1024}) {
                for (float time : new float[]{0.75f, 1.125f, 2.5f, 7.0f, 5400.0f}) {
                    check(seaScape, size, size, time, failures);
                }
            }
        }
        if (!failures.isEmpty()) {
            throw new AssertionError(String.join(System.lineSeparator(), failures));
        }
    }
}
