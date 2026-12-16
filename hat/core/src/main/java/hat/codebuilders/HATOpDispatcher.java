/*
 * Copyright (c) 2024-2026, Oracle and/or its affiliates. All rights reserved.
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
package hat.codebuilders;

import hat.dialect.HATOp;
import jdk.incubator.code.Op;
import optkl.codebuilders.BabylonOpDispatcher;
import optkl.codebuilders.ScopeAwareJavaOrC99StyleCodeBuilder;
import optkl.codebuilders.ScopedCodeBuilderContext;

import static hat.dialect.ArithMathOps.*;
import static hat.dialect.ArithMathOps.AddOp;
import static hat.dialect.ArithMathOps.ArithMathOp;
import static hat.dialect.ArithMathOps.CDivOp;
import static hat.dialect.ArithMathOps.ConstantOp;
import static hat.dialect.ArithMathOps.MMAOp;
import static hat.dialect.ArithMathOps.MinimumOp;
import static hat.dialect.ArithMathOps.PermuteOp;
import static hat.dialect.ArithMathOps.ReshapeOp;
import static hat.dialect.ArithMathOps.TransposeOp;
import static hat.dialect.HATPtrOp.HATPtrLengthOp;
import static hat.dialect.HATPtrOp.HATPtrLoadOp;
import static hat.dialect.HATPtrOp.HATPtrStoreOp;
import static hat.dialect.TileOps.AsTypeOp;
import static hat.dialect.TileOps.TileAxesOp;
import static hat.dialect.TileOps.TileNumBlockOp;
import static hat.dialect.TileOps.GatherOp;
import static hat.dialect.TileOps.LoadOp;
import static hat.dialect.TileOps.OffsetOp;
import static hat.dialect.TileOps.ScatterOp;
import static hat.dialect.TileOps.StoreOp;
import static hat.dialect.TileOps.TOp;
import static hat.dialect.TileOps.TileArangeOp;
import static hat.dialect.TileOps.TileConvOp;
import static hat.dialect.TileOps.TileDimMapOp;
import static hat.dialect.TileOps.TileFullOp;
import static hat.dialect.TileOps.TileIndexOp;
import static hat.dialect.TileOps.TileIndicesOp;
import static hat.dialect.TileOps.TileIrangeOp;
import static hat.dialect.TileOps.TileNumOp;
import static hat.dialect.TileOps.TileOnesOp;
import static hat.dialect.TileOps.TilePidOp;
import static hat.dialect.TileOps.TileShapeOp;
import static hat.dialect.TileOps.TileSumOp;
import static hat.dialect.TileOps.TileZerosOp;

/* this should not be too C99 specific but can reference HAT ops.  */
public interface HATOpDispatcher<T extends ScopeAwareJavaOrC99StyleCodeBuilder<T>> extends BabylonOpDispatcher<T, ScopedCodeBuilderContext> {

    T hatPtrLoadOp(HATPtrLoadOp hatPtrLoadOp);

    T hatPtrStoreOp(HATPtrStoreOp hatPtrStoreOp);

    T hatPtrLengthOp(HATPtrLengthOp hatPtrLengthOp);

    @Override
    default T recurse(Op op) {
        if (op instanceof HATOp hatOp) {
            switch (hatOp) {
                case HATPtrLoadOp hatPtrLoadOp -> hatPtrLoadOp(hatPtrLoadOp);
                case HATPtrStoreOp hatPtrStoreOp -> hatPtrStoreOp(hatPtrStoreOp);
                case HATPtrLengthOp hatPtrLengthOp -> hatPtrLengthOp(hatPtrLengthOp);
                default -> throw new IllegalStateException("handle nesting of hat op " + op);
            }
        } else if (op instanceof ArithMathOp || op instanceof TOp) {
            if (!(this instanceof TileOpDispatcher<?> dispatcher)) {
                throw new UnsupportedOperationException("Tile operation is unsupported: " + op.getClass().getSimpleName());
            }
            switch (op) {
                case ConstantOp constantOp -> dispatcher.tileConstantOp(constantOp);
                case AddOp addOp -> dispatcher.tileAddOp(addOp);
                case TransposeOp tileTransposeOp -> dispatcher.tileTransposeOp(tileTransposeOp);
                case MMAOp  tileMMAOp -> dispatcher.tileMMAOp(tileMMAOp);
                case CDivOp cDivOp -> dispatcher.cDivOp(cDivOp);
                case MinimumOp minOp -> dispatcher.minOp(minOp);
                case ReshapeOp reshapeOp -> dispatcher.reshapeOp(reshapeOp);
                case PermuteOp permuteOp -> dispatcher.permuteOp(permuteOp);
                case LessThanOp lessThanOp -> dispatcher.lessThanOp(lessThanOp);
                case GreaterThanOp greaterThanOp -> dispatcher.greaterThanOp(greaterThanOp);
                case AndOp andOp -> dispatcher.andOp(andOp);
                case OrOp orOp -> dispatcher.orOp(orOp);
                case MaxOp maxOp -> dispatcher.maxOp(maxOp);
                case MinOp minOp -> dispatcher.minOp(minOp);
                case MaximumOp maximumOp -> dispatcher.maximumOp(maximumOp);
                case TilePidOp idOp -> dispatcher.tileIdOp(idOp);
                case LoadOp loadOp -> dispatcher.tileLoadOp(loadOp);
                case StoreOp storeOp -> dispatcher.tileStoreOp(storeOp);
                case TileNumOp tileNumOp -> dispatcher.tileNumOp(tileNumOp);
                case TileFullOp tileFullOp -> dispatcher.tileFullOp(tileFullOp);
                case TileShapeOp tileShapeOp -> dispatcher.tileShapeOp(tileShapeOp);
                case TileSumOp tileSumOp -> dispatcher.tileSumOp(tileSumOp);
                case TileIndexOp tileIndexOp -> dispatcher.tileIndexOp(tileIndexOp);
                case TileZerosOp tileZerosOp -> dispatcher.tileZerosOp(tileZerosOp);
                case TileOnesOp tileOnesOp -> dispatcher.tileOnesOp(tileOnesOp);
                case TileIrangeOp tileIrangeOp -> dispatcher.tileIrangeOp(tileIrangeOp);
                case TileDimMapOp tileDimOp -> dispatcher.tileDimOp(tileDimOp);
                case TileArangeOp tileArangeOp -> dispatcher.tileArangeOp(tileArangeOp);
                case TileConvOp tileConvOp -> dispatcher.tileConvOp(tileConvOp);
                case GatherOp gatherOp -> dispatcher.tileGatherOp(gatherOp);
                case ScatterOp scatterOp -> dispatcher.tileScatterOp(scatterOp);
                case OffsetOp offsetOp -> dispatcher.tileOffsetOp(offsetOp);
                case TileIndicesOp indicesOp -> dispatcher.tileIndicesOp(indicesOp);
                case AsTypeOp asTypeOp -> dispatcher.asTypeOp(asTypeOp);
                case TileNumBlockOp tileNumBlockOp -> dispatcher.tileNumBlockOp(tileNumBlockOp);
                case TileAxesOp tileAxesOp -> dispatcher.tileAxesOp(tileAxesOp);
                default -> throw new IllegalStateException("Unhandled tile operation " + op);
            }
        } else {
            BabylonOpDispatcher.super.recurse(op);
        }
        return (T) this;
    }

    interface TileOpDispatcher<T> {
        T tileConstantOp(ConstantOp constantOp);

        T tileIdOp(TilePidOp tileIdOp);

        T tileLoadOp(LoadOp tileLoadOp);

        T tileAddOp(AddOp tileAddOp);

        T tileStoreOp(StoreOp tileStoreOp);

        T tileNumOp(TileNumOp tileNumOp);

        T tileFullOp(TileFullOp tileFullOp);

        T tileShapeOp(TileShapeOp tileShapeOp);

        T tileSumOp(TileSumOp tileSumOp);

        T tileIndexOp(TileIndexOp tileIndexOp);

        T tileTransposeOp(TransposeOp tileTransposeOp);

        T tileZerosOp(TileZerosOp tileZerosOp);

        T tileMMAOp(MMAOp tileMMAOp);

        T cDivOp(CDivOp cDivOp);

        T minOp(MinimumOp minOp);

        T tileIrangeOp(TileIrangeOp tileIrangeOp);

        T reshapeOp(ReshapeOp reshapeOp);

        T permuteOp(PermuteOp permuteOp);

        T tileDimOp(TileDimMapOp tileDimOp);

        T tileArangeOp(TileArangeOp tileArangeOp);

        T tileConvOp(TileConvOp tileConvOp);

        T tileOnesOp(TileOnesOp tileOnesOp);

        T tileGatherOp(GatherOp gatherOp);

        T tileScatterOp(ScatterOp scatterOp);

        T tileOffsetOp(OffsetOp offsetOp);

        T tileIndicesOp(TileIndicesOp indicesOp);

        T asTypeOp(AsTypeOp asTypeOp);

        T tileNumBlockOp(TileNumBlockOp tileNumBlockOp);

        T lessThanOp(LessThanOp lessThanOp);

        T greaterThanOp(GreaterThanOp greaterThanOp);

        T andOp(AndOp andOp);

        T orOp(OrOp orOp);

        T maxOp(MaxOp maxOp);

        T minOp(MinOp minOp);

        T maximumOp(MaximumOp maximumOp);

        T tileAxesOp(TileAxesOp tileAxesOp);
    }
}
