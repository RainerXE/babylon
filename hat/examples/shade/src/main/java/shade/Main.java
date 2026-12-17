/*
 * Copyright (c) 2024, Oracle and/or its affiliates. All rights reserved.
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
package shade;

import hat.Accelerator;
import hat.ComputeContext;
import hat.Accelerator.Compute;
import hat.NDRange;

import hat.backend.Backend;
import hat.buffer.F32Array;
import hat.buffer.Uniforms;
import jdk.incubator.code.Reflect;
import optkl.ifacemapper.MappableIface;
import shade.shaders.JuliaShader;

import java.lang.invoke.MethodHandles;

public class Main {

    @Reflect
    public static void penumbra(@MappableIface.RO Uniforms uniforms, @MappableIface.RW F32Array image,
                                float zoom, float centerOffset, float constantOffset, int yOrigin, int yStep) {
        JuliaShader.renderJulia(uniforms, image, zoom, centerOffset, constantOffset, yOrigin, yStep);
    }

    @Reflect
    public static void compute(ComputeContext computeContext, @MappableIface.RO Uniforms uniforms,
                               @MappableIface.RW F32Array image, int width, int height) {
        var frame = JuliaShader.frame(uniforms.iTime());
        float zoom = frame.x();
        float centerOffset = frame.y();
        float constantOffset = frame.z();
        int yOrigin = 0;
        int yStep = 1;
        computeContext.dispatchKernel(NDRange.of1D(width * height),
                () -> penumbra(uniforms, image, zoom, centerOffset, constantOffset, yOrigin, yStep));
    }

    public static void update(  Accelerator acc, Uniforms uniforms, F32Array f32Array, int width, int height) {
        acc.compute((@Reflect Compute) cc -> compute(cc, uniforms, f32Array, width, height));
    }

    static void main(String[] args) {
        var acc = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        var shader = ShaderViewer.of(acc, JuliaShader.class,1024, 1024);
        shader.startLoop((uniforms, f32Array) -> update( acc, uniforms, f32Array, shader.view.getWidth(), shader.view.getHeight()));
    }
}
