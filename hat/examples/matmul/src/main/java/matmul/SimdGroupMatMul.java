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
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.function.Consumer;

import static hat.HATMath.min;
import static hat.KernelContext.GIX;
import static hat.KernelContext.GIY;
import static hat.KernelContext.WRS;
import static hat.examples.common.StatUtils.dumpStatsToCSVFile;

final class SimdGroupMatMul {
    private static final int TILE_SIZE = 8;
    private static final int BLOCK_SIZE = 4 * TILE_SIZE;
    private static final int BLOCKED_MIN_SIZE = 256;
    private static final int WIDE_BFLOAT_COLUMNS = 8 * TILE_SIZE;
    private static final int WIDE_BFLOAT_MIN_SIZE = 1024;
    private static final NDRange.Tile2D WIDE_BFLOAT_TILE = NDRange.Tile2D.of(WIDE_BFLOAT_COLUMNS, BLOCK_SIZE);
    private static final int PAIRED_WARMUP_PAIRS = 5;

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
    private static void multiplyHalfBlocked(F16Array left, F16Array right,
                                                 F32Array output, int size) {
        int lastTile = size - TILE_SIZE;
        int row0 = GIY() * BLOCK_SIZE;
        int col0 = GIX() / WRS() * BLOCK_SIZE;
        // Repeat the last valid fragment for unused slots in partial output blocks.
        int row1 = min(row0 + TILE_SIZE, lastTile);
        int row2 = min(row0 + 2 * TILE_SIZE, lastTile);
        int row3 = min(row0 + 3 * TILE_SIZE, lastTile);
        int col1 = min(col0 + TILE_SIZE, lastTile);
        int col2 = min(col0 + 2 * TILE_SIZE, lastTile);
        int col3 = min(col0 + 3 * TILE_SIZE, lastTile);
        var shape = Tensor.shape(TILE_SIZE, TILE_SIZE, TILE_SIZE);
        Tensor acc00 = Tensor.zeros(shape, float.class);
        Tensor acc01 = Tensor.zeros(shape, float.class);
        Tensor acc02 = Tensor.zeros(shape, float.class);
        Tensor acc03 = Tensor.zeros(shape, float.class);
        Tensor acc10 = Tensor.zeros(shape, float.class);
        Tensor acc11 = Tensor.zeros(shape, float.class);
        Tensor acc12 = Tensor.zeros(shape, float.class);
        Tensor acc13 = Tensor.zeros(shape, float.class);
        Tensor acc20 = Tensor.zeros(shape, float.class);
        Tensor acc21 = Tensor.zeros(shape, float.class);
        Tensor acc22 = Tensor.zeros(shape, float.class);
        Tensor acc23 = Tensor.zeros(shape, float.class);
        Tensor acc30 = Tensor.zeros(shape, float.class);
        Tensor acc31 = Tensor.zeros(shape, float.class);
        Tensor acc32 = Tensor.zeros(shape, float.class);
        Tensor acc33 = Tensor.zeros(shape, float.class);

        for (int k = 0; k < size; k += TILE_SIZE) {
            // Four left and four right fragments feed all sixteen accumulators.
            Tensor a0 = Tensor.loadF16(left, row0, k, size, shape);
            Tensor a1 = Tensor.loadF16(left, row1, k, size, shape);
            Tensor a2 = Tensor.loadF16(left, row2, k, size, shape);
            Tensor a3 = Tensor.loadF16(left, row3, k, size, shape);
            Tensor b0 = Tensor.loadF16(right, k, col0, size, shape);
            Tensor b1 = Tensor.loadF16(right, k, col1, size, shape);
            Tensor b2 = Tensor.loadF16(right, k, col2, size, shape);
            Tensor b3 = Tensor.loadF16(right, k, col3, size, shape);

            acc00 = Tensor.mma(a0, b0, acc00);
            acc01 = Tensor.mma(a0, b1, acc01);
            acc02 = Tensor.mma(a0, b2, acc02);
            acc03 = Tensor.mma(a0, b3, acc03);
            acc10 = Tensor.mma(a1, b0, acc10);
            acc11 = Tensor.mma(a1, b1, acc11);
            acc12 = Tensor.mma(a1, b2, acc12);
            acc13 = Tensor.mma(a1, b3, acc13);
            acc20 = Tensor.mma(a2, b0, acc20);
            acc21 = Tensor.mma(a2, b1, acc21);
            acc22 = Tensor.mma(a2, b2, acc22);
            acc23 = Tensor.mma(a2, b3, acc23);
            acc30 = Tensor.mma(a3, b0, acc30);
            acc31 = Tensor.mma(a3, b1, acc31);
            acc32 = Tensor.mma(a3, b2, acc32);
            acc33 = Tensor.mma(a3, b3, acc33);
        }

        Tensor.store(output, row0, col0, acc00, size);
        if (col1 > col0) {
            Tensor.store(output, row0, col1, acc01, size);
        }
        if (col2 > col1) {
            Tensor.store(output, row0, col2, acc02, size);
        }
        if (col3 > col2) {
            Tensor.store(output, row0, col3, acc03, size);
        }
        if (row1 > row0) {
            Tensor.store(output, row1, col0, acc10, size);
            if (col1 > col0) {
                Tensor.store(output, row1, col1, acc11, size);
            }
            if (col2 > col1) {
                Tensor.store(output, row1, col2, acc12, size);
            }
            if (col3 > col2) {
                Tensor.store(output, row1, col3, acc13, size);
            }
        }
        if (row2 > row1) {
            Tensor.store(output, row2, col0, acc20, size);
            if (col1 > col0) {
                Tensor.store(output, row2, col1, acc21, size);
            }
            if (col2 > col1) {
                Tensor.store(output, row2, col2, acc22, size);
            }
            if (col3 > col2) {
                Tensor.store(output, row2, col3, acc23, size);
            }
        }
        if (row3 > row2) {
            Tensor.store(output, row3, col0, acc30, size);
            if (col1 > col0) {
                Tensor.store(output, row3, col1, acc31, size);
            }
            if (col2 > col1) {
                Tensor.store(output, row3, col2, acc32, size);
            }
            if (col3 > col2) {
                Tensor.store(output, row3, col3, acc33, size);
            }
        }
    }

    @Reflect
    private static void multiplyBFloatBlocked(BF16Array left, BF16Array right,
                                                 F32Array output, int size) {
        int lastTile = size - TILE_SIZE;
        int row0 = GIY() * BLOCK_SIZE;
        int col0 = GIX() / WRS() * BLOCK_SIZE;
        // Repeat the last valid fragment for unused slots in partial output blocks.
        int row1 = min(row0 + TILE_SIZE, lastTile);
        int row2 = min(row0 + 2 * TILE_SIZE, lastTile);
        int row3 = min(row0 + 3 * TILE_SIZE, lastTile);
        int col1 = min(col0 + TILE_SIZE, lastTile);
        int col2 = min(col0 + 2 * TILE_SIZE, lastTile);
        int col3 = min(col0 + 3 * TILE_SIZE, lastTile);
        var shape = Tensor.shape(TILE_SIZE, TILE_SIZE, TILE_SIZE);
        Tensor acc00 = Tensor.zeros(shape, float.class);
        Tensor acc01 = Tensor.zeros(shape, float.class);
        Tensor acc02 = Tensor.zeros(shape, float.class);
        Tensor acc03 = Tensor.zeros(shape, float.class);
        Tensor acc10 = Tensor.zeros(shape, float.class);
        Tensor acc11 = Tensor.zeros(shape, float.class);
        Tensor acc12 = Tensor.zeros(shape, float.class);
        Tensor acc13 = Tensor.zeros(shape, float.class);
        Tensor acc20 = Tensor.zeros(shape, float.class);
        Tensor acc21 = Tensor.zeros(shape, float.class);
        Tensor acc22 = Tensor.zeros(shape, float.class);
        Tensor acc23 = Tensor.zeros(shape, float.class);
        Tensor acc30 = Tensor.zeros(shape, float.class);
        Tensor acc31 = Tensor.zeros(shape, float.class);
        Tensor acc32 = Tensor.zeros(shape, float.class);
        Tensor acc33 = Tensor.zeros(shape, float.class);

        for (int k = 0; k < size; k += TILE_SIZE) {
            // Four left and four right fragments feed all sixteen accumulators.
            Tensor a0 = Tensor.loadBF16(left, row0, k, size, shape);
            Tensor a1 = Tensor.loadBF16(left, row1, k, size, shape);
            Tensor a2 = Tensor.loadBF16(left, row2, k, size, shape);
            Tensor a3 = Tensor.loadBF16(left, row3, k, size, shape);
            Tensor b0 = Tensor.loadBF16(right, k, col0, size, shape);
            Tensor b1 = Tensor.loadBF16(right, k, col1, size, shape);
            Tensor b2 = Tensor.loadBF16(right, k, col2, size, shape);
            Tensor b3 = Tensor.loadBF16(right, k, col3, size, shape);

            acc00 = Tensor.mma(a0, b0, acc00);
            acc01 = Tensor.mma(a0, b1, acc01);
            acc02 = Tensor.mma(a0, b2, acc02);
            acc03 = Tensor.mma(a0, b3, acc03);
            acc10 = Tensor.mma(a1, b0, acc10);
            acc11 = Tensor.mma(a1, b1, acc11);
            acc12 = Tensor.mma(a1, b2, acc12);
            acc13 = Tensor.mma(a1, b3, acc13);
            acc20 = Tensor.mma(a2, b0, acc20);
            acc21 = Tensor.mma(a2, b1, acc21);
            acc22 = Tensor.mma(a2, b2, acc22);
            acc23 = Tensor.mma(a2, b3, acc23);
            acc30 = Tensor.mma(a3, b0, acc30);
            acc31 = Tensor.mma(a3, b1, acc31);
            acc32 = Tensor.mma(a3, b2, acc32);
            acc33 = Tensor.mma(a3, b3, acc33);
        }

        Tensor.store(output, row0, col0, acc00, size);
        if (col1 > col0) {
            Tensor.store(output, row0, col1, acc01, size);
        }
        if (col2 > col1) {
            Tensor.store(output, row0, col2, acc02, size);
        }
        if (col3 > col2) {
            Tensor.store(output, row0, col3, acc03, size);
        }
        if (row1 > row0) {
            Tensor.store(output, row1, col0, acc10, size);
            if (col1 > col0) {
                Tensor.store(output, row1, col1, acc11, size);
            }
            if (col2 > col1) {
                Tensor.store(output, row1, col2, acc12, size);
            }
            if (col3 > col2) {
                Tensor.store(output, row1, col3, acc13, size);
            }
        }
        if (row2 > row1) {
            Tensor.store(output, row2, col0, acc20, size);
            if (col1 > col0) {
                Tensor.store(output, row2, col1, acc21, size);
            }
            if (col2 > col1) {
                Tensor.store(output, row2, col2, acc22, size);
            }
            if (col3 > col2) {
                Tensor.store(output, row2, col3, acc23, size);
            }
        }
        if (row3 > row2) {
            Tensor.store(output, row3, col0, acc30, size);
            if (col1 > col0) {
                Tensor.store(output, row3, col1, acc31, size);
            }
            if (col2 > col1) {
                Tensor.store(output, row3, col2, acc32, size);
            }
            if (col3 > col2) {
                Tensor.store(output, row3, col3, acc33, size);
            }
        }
    }

    @Reflect
    private static void multiplyBFloatWide(BF16Array left, BF16Array right, F32Array output, int size) {
        int row = GIY() * BLOCK_SIZE;
        int col = GIX() / WRS() * WIDE_BFLOAT_COLUMNS;
        var shape = Tensor.shape(TILE_SIZE, TILE_SIZE, TILE_SIZE);

        Tensor acc00 = Tensor.zeros(shape, float.class);
        Tensor acc01 = Tensor.zeros(shape, float.class);
        Tensor acc02 = Tensor.zeros(shape, float.class);
        Tensor acc03 = Tensor.zeros(shape, float.class);
        Tensor acc04 = Tensor.zeros(shape, float.class);
        Tensor acc05 = Tensor.zeros(shape, float.class);
        Tensor acc06 = Tensor.zeros(shape, float.class);
        Tensor acc07 = Tensor.zeros(shape, float.class);

        Tensor acc10 = Tensor.zeros(shape, float.class);
        Tensor acc11 = Tensor.zeros(shape, float.class);
        Tensor acc12 = Tensor.zeros(shape, float.class);
        Tensor acc13 = Tensor.zeros(shape, float.class);
        Tensor acc14 = Tensor.zeros(shape, float.class);
        Tensor acc15 = Tensor.zeros(shape, float.class);
        Tensor acc16 = Tensor.zeros(shape, float.class);
        Tensor acc17 = Tensor.zeros(shape, float.class);

        Tensor acc20 = Tensor.zeros(shape, float.class);
        Tensor acc21 = Tensor.zeros(shape, float.class);
        Tensor acc22 = Tensor.zeros(shape, float.class);
        Tensor acc23 = Tensor.zeros(shape, float.class);
        Tensor acc24 = Tensor.zeros(shape, float.class);
        Tensor acc25 = Tensor.zeros(shape, float.class);
        Tensor acc26 = Tensor.zeros(shape, float.class);
        Tensor acc27 = Tensor.zeros(shape, float.class);

        Tensor acc30 = Tensor.zeros(shape, float.class);
        Tensor acc31 = Tensor.zeros(shape, float.class);
        Tensor acc32 = Tensor.zeros(shape, float.class);
        Tensor acc33 = Tensor.zeros(shape, float.class);
        Tensor acc34 = Tensor.zeros(shape, float.class);
        Tensor acc35 = Tensor.zeros(shape, float.class);
        Tensor acc36 = Tensor.zeros(shape, float.class);
        Tensor acc37 = Tensor.zeros(shape, float.class);

        for (int k = 0; k < size; k += TILE_SIZE) {
            // Each left fragment contributes to eight output fragments.
            Tensor a0 = Tensor.loadBF16(left, row, k, size, shape);
            Tensor a1 = Tensor.loadBF16(left, row + TILE_SIZE, k, size, shape);
            Tensor a2 = Tensor.loadBF16(left, row + 2 * TILE_SIZE, k, size, shape);
            Tensor a3 = Tensor.loadBF16(left, row + 3 * TILE_SIZE, k, size, shape);
            Tensor b0 = Tensor.loadBF16(right, k, col, size, shape);
            Tensor b1 = Tensor.loadBF16(right, k, col + TILE_SIZE, size, shape);
            Tensor b2 = Tensor.loadBF16(right, k, col + 2 * TILE_SIZE, size, shape);
            Tensor b3 = Tensor.loadBF16(right, k, col + 3 * TILE_SIZE, size, shape);
            Tensor b4 = Tensor.loadBF16(right, k, col + 4 * TILE_SIZE, size, shape);
            Tensor b5 = Tensor.loadBF16(right, k, col + 5 * TILE_SIZE, size, shape);
            Tensor b6 = Tensor.loadBF16(right, k, col + 6 * TILE_SIZE, size, shape);
            Tensor b7 = Tensor.loadBF16(right, k, col + 7 * TILE_SIZE, size, shape);

            acc00 = Tensor.mma(a0, b0, acc00);
            acc01 = Tensor.mma(a0, b1, acc01);
            acc02 = Tensor.mma(a0, b2, acc02);
            acc03 = Tensor.mma(a0, b3, acc03);
            acc04 = Tensor.mma(a0, b4, acc04);
            acc05 = Tensor.mma(a0, b5, acc05);
            acc06 = Tensor.mma(a0, b6, acc06);
            acc07 = Tensor.mma(a0, b7, acc07);

            acc10 = Tensor.mma(a1, b0, acc10);
            acc11 = Tensor.mma(a1, b1, acc11);
            acc12 = Tensor.mma(a1, b2, acc12);
            acc13 = Tensor.mma(a1, b3, acc13);
            acc14 = Tensor.mma(a1, b4, acc14);
            acc15 = Tensor.mma(a1, b5, acc15);
            acc16 = Tensor.mma(a1, b6, acc16);
            acc17 = Tensor.mma(a1, b7, acc17);

            acc20 = Tensor.mma(a2, b0, acc20);
            acc21 = Tensor.mma(a2, b1, acc21);
            acc22 = Tensor.mma(a2, b2, acc22);
            acc23 = Tensor.mma(a2, b3, acc23);
            acc24 = Tensor.mma(a2, b4, acc24);
            acc25 = Tensor.mma(a2, b5, acc25);
            acc26 = Tensor.mma(a2, b6, acc26);
            acc27 = Tensor.mma(a2, b7, acc27);

            acc30 = Tensor.mma(a3, b0, acc30);
            acc31 = Tensor.mma(a3, b1, acc31);
            acc32 = Tensor.mma(a3, b2, acc32);
            acc33 = Tensor.mma(a3, b3, acc33);
            acc34 = Tensor.mma(a3, b4, acc34);
            acc35 = Tensor.mma(a3, b5, acc35);
            acc36 = Tensor.mma(a3, b6, acc36);
            acc37 = Tensor.mma(a3, b7, acc37);
        }

        Tensor.store(output, row, col, acc00, size);
        Tensor.store(output, row, col + TILE_SIZE, acc01, size);
        Tensor.store(output, row, col + 2 * TILE_SIZE, acc02, size);
        Tensor.store(output, row, col + 3 * TILE_SIZE, acc03, size);
        Tensor.store(output, row, col + 4 * TILE_SIZE, acc04, size);
        Tensor.store(output, row, col + 5 * TILE_SIZE, acc05, size);
        Tensor.store(output, row, col + 6 * TILE_SIZE, acc06, size);
        Tensor.store(output, row, col + 7 * TILE_SIZE, acc07, size);

        Tensor.store(output, row + TILE_SIZE, col, acc10, size);
        Tensor.store(output, row + TILE_SIZE, col + TILE_SIZE, acc11, size);
        Tensor.store(output, row + TILE_SIZE, col + 2 * TILE_SIZE, acc12, size);
        Tensor.store(output, row + TILE_SIZE, col + 3 * TILE_SIZE, acc13, size);
        Tensor.store(output, row + TILE_SIZE, col + 4 * TILE_SIZE, acc14, size);
        Tensor.store(output, row + TILE_SIZE, col + 5 * TILE_SIZE, acc15, size);
        Tensor.store(output, row + TILE_SIZE, col + 6 * TILE_SIZE, acc16, size);
        Tensor.store(output, row + TILE_SIZE, col + 7 * TILE_SIZE, acc17, size);

        Tensor.store(output, row + 2 * TILE_SIZE, col, acc20, size);
        Tensor.store(output, row + 2 * TILE_SIZE, col + TILE_SIZE, acc21, size);
        Tensor.store(output, row + 2 * TILE_SIZE, col + 2 * TILE_SIZE, acc22, size);
        Tensor.store(output, row + 2 * TILE_SIZE, col + 3 * TILE_SIZE, acc23, size);
        Tensor.store(output, row + 2 * TILE_SIZE, col + 4 * TILE_SIZE, acc24, size);
        Tensor.store(output, row + 2 * TILE_SIZE, col + 5 * TILE_SIZE, acc25, size);
        Tensor.store(output, row + 2 * TILE_SIZE, col + 6 * TILE_SIZE, acc26, size);
        Tensor.store(output, row + 2 * TILE_SIZE, col + 7 * TILE_SIZE, acc27, size);

        Tensor.store(output, row + 3 * TILE_SIZE, col, acc30, size);
        Tensor.store(output, row + 3 * TILE_SIZE, col + TILE_SIZE, acc31, size);
        Tensor.store(output, row + 3 * TILE_SIZE, col + 2 * TILE_SIZE, acc32, size);
        Tensor.store(output, row + 3 * TILE_SIZE, col + 3 * TILE_SIZE, acc33, size);
        Tensor.store(output, row + 3 * TILE_SIZE, col + 4 * TILE_SIZE, acc34, size);
        Tensor.store(output, row + 3 * TILE_SIZE, col + 5 * TILE_SIZE, acc35, size);
        Tensor.store(output, row + 3 * TILE_SIZE, col + 6 * TILE_SIZE, acc36, size);
        Tensor.store(output, row + 3 * TILE_SIZE, col + 7 * TILE_SIZE, acc37, size);
    }

    @Reflect
    static void dispatchHalf(ComputeContext cc, F16Array left, F16Array right, F32Array output,
                             int size, NDRange range, boolean blocked, int repetitions) {
        if (blocked) {
            cc.dispatchKernel(range, repetitions, () -> multiplyHalfBlocked(left, right, output, size));
        } else {
            cc.dispatchKernel(range, repetitions, () -> multiplyHalf(left, right, output, size));
        }
    }

    @Reflect
    static void dispatchBFloat(ComputeContext cc, BF16Array left, BF16Array right, F32Array output,
                               int size, NDRange range, boolean blocked, int repetitions) {
        if (WIDE_BFLOAT_TILE.equals(range.tile())) {
            cc.dispatchKernel(range, repetitions, () -> multiplyBFloatWide(left, right, output, size));
        } else if (blocked) {
            cc.dispatchKernel(range, repetitions, () -> multiplyBFloatBlocked(left, right, output, size));
        } else {
            cc.dispatchKernel(range, repetitions, () -> multiplyBFloat(left, right, output, size));
        }
    }

    @Reflect
    static void dispatchIndependent(ComputeContext cc, Object[] left, Object[] right, F32Array[] outputs,
                                    int size, NDRange halfRange, NDRange bfloatRange, boolean blocked, boolean serial) {
        var launches = new ArrayList<ComputeContext.KernelDispatch>(outputs.length);
        boolean wideBFloat = WIDE_BFLOAT_TILE.equals(bfloatRange.tile());
        for (int i = 0; i < outputs.length; i++) {
            F32Array output = outputs[i];
            if (left[i] instanceof BF16Array a) {
                BF16Array b = (BF16Array) right[i];
                if (wideBFloat) {
                    launches.add(new ComputeContext.KernelDispatch(bfloatRange, () -> multiplyBFloatWide(a, b, output, size)));
                } else if (blocked) {
                    launches.add(new ComputeContext.KernelDispatch(bfloatRange, () -> multiplyBFloatBlocked(a, b, output, size)));
                } else {
                    launches.add(new ComputeContext.KernelDispatch(bfloatRange, () -> multiplyBFloat(a, b, output, size)));
                }
            } else {
                F16Array a = (F16Array) left[i];
                F16Array b = (F16Array) right[i];
                if (blocked) {
                    launches.add(new ComputeContext.KernelDispatch(halfRange, () -> multiplyHalfBlocked(a, b, output, size)));
                } else {
                    launches.add(new ComputeContext.KernelDispatch(halfRange, () -> multiplyHalf(a, b, output, size)));
                }
            }
        }
        if (serial) {
            for (var launch : launches) {
                cc.dispatchKernel(launch.range(), launch.kernel());
            }
        } else {
            cc.dispatchKernelBatch(launches);
        }
    }

    static NDRange dispatchRange(int size, boolean blocked, boolean bfloat) {
        if (bfloat && blocked && size >= WIDE_BFLOAT_MIN_SIZE && size % WIDE_BFLOAT_COLUMNS == 0) {
            return NDRange.NDRange2D.of(NDRange.Global2D.of(size, size), NDRange.Local2D.of(64, 2),
                    WIDE_BFLOAT_TILE, NDRange.Warp2D.of(true, false));
        }
        int tile = blocked ? BLOCK_SIZE : TILE_SIZE;
        int grid = Math.ceilDiv(size, tile) * tile;
        return NDRange.NDRange2D.of(NDRange.Global2D.of(grid, grid), NDRange.Local2D.of(blocked ? 64 : 32, 1),
                NDRange.Tile2D.of(tile, tile), NDRange.Warp2D.of(true, false));
    }

    static int batchSize(String[] args) {
        int size = 1;
        String prefix = "--batch-size=";
        for (String arg : args) {
            if (arg.startsWith(prefix)) {
                size = Integer.parseInt(arg.substring(prefix.length()));
            }
        }
        if (size <= 0) {
            throw new IllegalArgumentException("SIMD-group batch size must be positive");
        }
        return size;
    }

    static List<List<Long>> measurePaired(int iterations, int jobs, Consumer<Boolean> dispatch,
                                          Consumer<Boolean> verify) {
        if (verify != null) {
            verify.accept(true);
            verify.accept(false);
        }
        var separateTimes = new ArrayList<Long>(iterations);
        var batchedTimes = new ArrayList<Long>(iterations);
        for (int pair = -PAIRED_WARMUP_PAIRS; pair < iterations; pair++) {
            boolean separateFirst = ((pair + PAIRED_WARMUP_PAIRS) & 1) == 0;
            for (int pass = 0; pass < 2; pass++) {
                boolean separate = (pass == 0) == separateFirst;
                long start = System.nanoTime();
                dispatch.accept(separate);
                long elapsed = System.nanoTime() - start;
                if (pair >= 0) {
                    (separate ? separateTimes : batchedTimes).add(elapsed / jobs);
                }
            }
        }
        if (verify != null) {
            verify.accept(true);
            verify.accept(false);
        }
        return List.of(separateTimes, batchedTimes);
    }

    static void run(ParseArgs.Options options, String name, boolean bfloat, String[] args) {
        int size = options.size();
        int repetitions = batchSize(args);
        if (size <= 0 || size % TILE_SIZE != 0 || options.iterations() <= 0) {
            throw new IllegalArgumentException("SIMD-group matmul requires a positive size divisible by 8 and at least one iteration");
        }

        var flags = Arrays.asList(args);
        boolean paired = flags.contains("--paired");
        boolean independent = paired || flags.contains("--independent-buffers");
        boolean serial = flags.contains("--serial");
        boolean mixed = flags.contains("--mixed-precision");
        if (paired && serial) {
            throw new IllegalArgumentException("--paired already runs both submission modes and cannot be used with --serial");
        }
        if ((mixed || serial) && !independent) {
            throw new IllegalArgumentException("--serial and --mixed-precision require --independent-buffers");
        }
        int jobs = independent ? repetitions : 1;
        int elements = Math.multiplyExact(size, size);
        var accelerator = new Accelerator(MethodHandles.lookup(), Backend.FIRST);
        if (!accelerator.backend.getName().equals("hat.backend.ffi.MetalBackend")) {
            throw new UnsupportedOperationException("SIMD-group matmul requires the Metal backend");
        }

        boolean blocked = size >= BLOCKED_MIN_SIZE;
        var halfRange = dispatchRange(size, blocked, false);
        var bfloatRange = dispatchRange(size, blocked, true);
        var outputs = new F32Array[jobs];
        var left = new Object[jobs];
        var right = new Object[jobs];
        var random = new Random(19);
        var hostLeft = new float[elements];
        var hostRight = new float[elements];
        var references = options.checkResult() ? new float[jobs][] : null;
        for (int job = 0; job < jobs; job++) {
            outputs[job] = F32Array.create(accelerator, elements);
            boolean useBFloat = bfloat ^ (mixed && job % 2 != 0);
            if (useBFloat) {
                var a = BF16Array.create(accelerator, elements);
                var b = BF16Array.create(accelerator, elements);
                for (int i = 0; i < elements; i++) {
                    BF16 x = BF16.of(random.nextFloat() - 0.5f);
                    BF16 y = BF16.of(random.nextFloat() - 0.5f);
                    a.array(i).value(x.value());
                    b.array(i).value(y.value());
                    hostLeft[i] = BF16.bfloat162float(x);
                    hostRight[i] = BF16.bfloat162float(y);
                }
                left[job] = a;
                right[job] = b;
            } else {
                var a = F16Array.create(accelerator, elements);
                var b = F16Array.create(accelerator, elements);
                for (int i = 0; i < elements; i++) {
                    F16 x = F16.of(random.nextFloat() - 0.5f);
                    F16 y = F16.of(random.nextFloat() - 0.5f);
                    a.array(i).value(x.value());
                    b.array(i).value(y.value());
                    hostLeft[i] = F16.f16ToFloat(x);
                    hostRight[i] = F16.f16ToFloat(y);
                }
                left[job] = a;
                right[job] = b;
            }
            if (references != null) {
                references[job] = referenceProduct(hostLeft, hostRight, size);
            }
        }

        String label = name + "-" + size;
        if (repetitions > 1) {
            label += "-batch-" + repetitions;
        }
        if (independent) {
            label += "-independent";
            if (paired) {
                label += "-paired";
            } else if (serial) {
                label += "-serial";
            }
            if (mixed) {
                label += "-mixed";
            }
        }
        String csvFile = "table-results-mxm-" + label + ".csv";

        if (paired) {
            Consumer<Boolean> launch = mode -> {
                boolean separate = mode;
                accelerator.compute((@Reflect Compute) cc -> dispatchIndependent(cc,
                        left, right, outputs, size, halfRange, bfloatRange, blocked, separate));
            };
            Consumer<Boolean> verify = references == null ? null : separate -> {
                // Clear the shared outputs so either mode must write its own result.
                for (var output : outputs) {
                    for (int i = 0; i < elements; i++) {
                        output.array(i, Float.NaN);
                    }
                }
                launch.accept(separate);
                for (int job = 0; job < jobs; job++) {
                    checkOutput(outputs[job], references[job]);
                }
            };
            var timings = measurePaired(options.iterations(), jobs, launch, verify);
            if (options.verbose()) {
                for (int i = 0; i < options.iterations(); i++) {
                    IO.println("Pair " + (i + 1) + " separate " + timings.getFirst().get(i)
                            + " ns/dispatch, batched " + timings.getLast().get(i) + " ns/dispatch");
                }
            }
            dumpStatsToCSVFile(timings, List.of("separate_ns_per_dispatch", "batched_ns_per_dispatch"), csvFile);
            return;
        }

        Compute dispatch;
        if (independent) {
            dispatch = (@Reflect Compute) cc -> dispatchIndependent(cc,
                    left, right, outputs, size, halfRange, bfloatRange, blocked, serial);
        } else if (bfloat) {
            var a = (BF16Array) left[0];
            var b = (BF16Array) right[0];
            var output = outputs[0];
            dispatch = (@Reflect Compute) cc -> dispatchBFloat(cc, a, b, output, size, bfloatRange, blocked, repetitions);
        } else {
            var a = (F16Array) left[0];
            var b = (F16Array) right[0];
            var output = outputs[0];
            dispatch = (@Reflect Compute) cc -> dispatchHalf(cc, a, b, output, size, halfRange, blocked, repetitions);
        }
        if (repetitions > 1) {
            IO.println("[INFO] Dispatches per timed iteration: " + repetitions + " (CSV reports ns per dispatch)");
        }
        var timers = new ArrayList<Long>();
        for (int i = 0; i < options.iterations(); i++) {
            long start = System.nanoTime();
            accelerator.compute(dispatch);
            long elapsed = System.nanoTime() - start;
            timers.add(elapsed / repetitions);
            if (options.verbose()) {
                IO.println("Elapsed Time: " + elapsed / repetitions + " ns");
            }

            if (references != null && (i == 0 || i == options.iterations() - 1)) {
                for (int job = 0; job < jobs; job++) {
                    checkOutput(outputs[job], references[job]);
                }
            }
        }

        dumpStatsToCSVFile(List.of(timers), List.of(label), csvFile);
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
