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
package shade.shaders;

import jdk.incubator.code.Reflect;

final class ShaderMath {
    private ShaderMath() { }

    // Hashes amplify the final bit of sin or cos. Use the same FP32 operations
    // on the host and device for the bounded angles used by these shaders.
    @Reflect
    static float hashTrig(float angle, int quarterTurns) {
        float scaled = angle * 0.6366197723675814f;
        int quadrant = (int) (scaled + (scaled < 0.0f ? -0.5f : 0.5f));
        // Split pi/2 so the leading product is exact for these quadrants.
        float x = (angle - quadrant * 1.5703125f) - quadrant * 0.0004838267948966192f;
        float x2 = x * x;
        int phase = (quadrant + quarterTurns) & 3;
        float value;
        if ((phase & 1) == 0) {
            value = x + x * x2 * (-1.0f / 6.0f + x2 * (1.0f / 120.0f
                    + x2 * (-1.0f / 5040.0f + x2 * (1.0f / 362880.0f))));
        } else {
            value = 1.0f + x2 * (-0.5f + x2 * (1.0f / 24.0f
                    + x2 * (-1.0f / 720.0f + x2 * (1.0f / 40320.0f - x2 * (1.0f / 3628800.0f)))));
        }
        return (phase & 2) == 0 ? value : -value;
    }
}
