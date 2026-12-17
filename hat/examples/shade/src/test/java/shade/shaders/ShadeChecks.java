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
import hat.backend.Backend;
import hat.buffer.F32Array;
import hat.buffer.Uniforms;
import hat.types.vec2;
import hat.types.vec4;
import jdk.incubator.code.Reflect;
import shade.Main;

import java.lang.invoke.MethodHandles;
import java.util.ArrayList;
import java.util.List;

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

        String workload = fixture.entryPoint().getSimpleName() + " " + width + "x" + height + " at " + time;
        int mismatches = 0;
        float maxError = 0.0f;
        for (int y = 0; y < height; y++) {
            int fragmentY = fixture.invertY() ? height - y : y;
            for (int x = 0; x < width; x++) {
                var color = fixture.shader().pixel(uniforms, vec4.vec4(0.0f), vec2.vec2(x, fragmentY));
                float[] expected = {color.x(), color.y(), color.z()};
                for (int lane = 0; lane < expected.length; lane++) {
                    float error = Math.abs(expected[lane] - output.array(3 * (y * width + x) + lane));
                    if (!(error <= TOLERANCE)) {
                        mismatches++;
                    }
                    if (Float.isFinite(error)) {
                        maxError = Math.max(maxError, error);
                    }
                }
            }
        }
        if (mismatches == 0) {
            IO.println(workload + " matched Java, maximum error " + maxError);
        } else {
            failures.add(workload + " had " + mismatches + " RGB mismatches, maximum finite error " + maxError);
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

    public static void main(String[] args) throws IllegalAccessException {
        checkHashTrigonometry();
        List<String> failures = new ArrayList<>();
        var main = new Fixture(Main.class, JuliaShader::mainImage, Main::update, false);
        check(main, 256, 256, 0.75f, failures);
        check(main, 192, 144, 1.125f, failures);

        var shaders = List.of(
                new Fixture(JuliaShader.class, JuliaShader::mainImage, (acc, uniforms, output, width, height) ->
                        acc.compute((@Reflect Compute) cc -> JuliaShader.compute(cc, uniforms, output, width, height)), true),
                new Fixture(AcesShader.class, AcesShader::mainImage, (acc, uniforms, output, width, height) ->
                        acc.compute((@Reflect Compute) cc -> AcesShader.compute(cc, uniforms, output, width, height)), true),
                new Fixture(RandShader.class, RandShader::mainImage, (acc, uniforms, output, width, height) ->
                        acc.compute((@Reflect Compute) cc -> RandShader.compute(cc, uniforms, output, width, height)), true),
                new Fixture(TruchetShader.class, TruchetShader::mainImage, (acc, uniforms, output, width, height) ->
                        acc.compute((@Reflect Compute) cc -> TruchetShader.compute(cc, uniforms, output, width, height)), true),
                new Fixture(Truchet2Shader.class, Truchet2Shader::mainImage, (acc, uniforms, output, width, height) ->
                        acc.compute((@Reflect Compute) cc -> Truchet2Shader.compute(cc, uniforms, output, width, height)), true));
        for (var shader : shaders) {
            check(shader, 64, 64, 0.75f, failures);
            check(shader, 96, 72, 1.125f, failures);
        }
        if (!failures.isEmpty()) {
            throw new AssertionError(String.join(System.lineSeparator(), failures));
        }
    }
}
