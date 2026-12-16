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

package hat.backend.ffi;

import hat.ComputeContext;
import hat.Config;
import hat.NDRange;
import hat.buffer.ArgArray;
import hat.buffer.DispatchContext;
import hat.callgraph.KernelCallGraph;
import hat.codebuilders.C99HATKernelBuilder;
import optkl.ifacemapper.BufferState;
import optkl.ifacemapper.BufferTracker;
import optkl.ifacemapper.MappableIface;

import java.lang.foreign.Arena;
import java.lang.invoke.MethodHandles;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

public abstract class C99FFIBackend extends FFIBackendDriver implements BufferTracker {

    protected C99FFIBackend(Arena arena, MethodHandles.Lookup lookup, String libName, Config config) {
        super(arena, lookup, libName, config);
    }

    public static class CompiledKernel {
        public final C99FFIBackend c99FFIBackend;
        public final KernelCallGraph kernelCallGraph;
        public final BackendBridge.CompilationUnitBridge.KernelBridge kernelBridge;
        public final ArgArray argArray;
        public final DispatchContext dispatchContext;

        public CompiledKernel(C99FFIBackend c99FFIBackend, KernelCallGraph kernelCallGraph, BackendBridge.CompilationUnitBridge.KernelBridge kernelBridge, Object[] dispatchContextAndArgs) {
            this.c99FFIBackend = c99FFIBackend;
            this.kernelCallGraph = kernelCallGraph;
            this.kernelBridge = kernelBridge;
            this.dispatchContext = (DispatchContext) dispatchContextAndArgs[0];
            this.argArray = ArgArray.create(kernelCallGraph.computeCallGraph.computeContext.accelerator(), kernelCallGraph, dispatchContextAndArgs);
        }

        public void dispatch( NDRange ndRange, Object[] dispatchContextAndArgs) {
            DispatchContext.setGrid(dispatchContext, ndRange);

            // Set Tile

            dispatchContext.tlx(0);
            dispatchContext.tly(0);
            dispatchContext.tlz(0);
            if (ndRange.hasTile()) {
                switch (ndRange.tile()) {
                    case NDRange.Tile1D tile1D -> {
                        dispatchContext.tlx(tile1D.x());
                    }
                    case NDRange.Tile2D tile2D -> {
                        dispatchContext.tlx(tile2D.x());
                        dispatchContext.tly(tile2D.y());
                    }
                    case NDRange.Tile3D tile3D -> {
                        dispatchContext.tlx(tile3D.x());
                        dispatchContext.tly(tile3D.y());
                        dispatchContext.tlz(tile3D.z());
                    }
                    case null, default ->
                            throw new IllegalArgumentException("Unknown global range " + ndRange.tile().getClass());
                }
            }

            // Set warp
            dispatchContext.wsx(0);
            dispatchContext.wsy(0);
            dispatchContext.wsz(0);
            if (ndRange.hasWarp()) {
                switch (ndRange.warp()) {
                    case NDRange.Warp1D warp1D -> {
                        dispatchContext.wsx(warp1D.x() ? 1 : 0);
                    }
                    case NDRange.Warp2D warp2D -> {
                        dispatchContext.wsx(warp2D.x() ? 1 : 0);
                        dispatchContext.wsy(warp2D.y() ? 1 : 0);
                    }
                    case NDRange.Warp3D warp3D -> {
                        dispatchContext.wsx(warp3D.x() ? 1 : 0);
                        dispatchContext.wsy(warp3D.y() ? 1 : 0);
                        dispatchContext.wsz(warp3D.z() ? 1 : 0);
                    }
                    case null, default ->
                            throw new IllegalArgumentException("Unknown global range " + ndRange.warp().getClass());
                }
            }
            // Set the tile Model
            dispatchContext.type(dispatchContext.type());

            dispatchContextAndArgs[0] = this.dispatchContext;
            ArgArray.update(argArray, kernelCallGraph, dispatchContextAndArgs);
            kernelBridge.ndRange(this.argArray);
        }
    }


    public Map<KernelCallGraph, CompiledKernel> kernelCallGraphCompiledCodeMap = new HashMap<>();

    public abstract String createCode(KernelCallGraph kernelCallGraph, Object... justArgs);

    @Override
    public void computeContextHandoff(ComputeContext computeContext) {
        computeContext.computeCallGraph().callDag.entryPoint.funcOp(injectBufferTracking(config(), computeContext.lookup(), computeContext.computeCallGraph().callDag.entryPoint.funcOp()));
    }

    @Override
    public void dispatchCompute(ComputeContext computeContext, Object... args) {
        backendBridge.computeStart();
        computeContext.invokeWithArgs(args);
        backendBridge.computeEnd();
    }

    @Override
    public final void dispatchKernel(KernelCallGraph kernelCallGraph, NDRange ndRange, Object... dispatchContextAndArgs) {
        CompiledKernel compiledKernel = kernelCallGraphCompiledCodeMap.computeIfAbsent(kernelCallGraph, (_) -> {
            String code = createCode(kernelCallGraph,Arrays.copyOfRange(dispatchContextAndArgs,1,dispatchContextAndArgs.length));
            if (config().showCode()) {
                IO.println(code);
            }
            var compilationUnit = backendBridge.compile(code, 0);
            if (compilationUnit.ok()) {
                var kernel = compilationUnit.getKernel(kernelCallGraph.callDag.entryPoint.method().getName());
                return new CompiledKernel(this, kernelCallGraph,  kernel, dispatchContextAndArgs);
            } else {
                throw new IllegalStateException("backend failed to compile ");
            }
        });
        compiledKernel.dispatch(ndRange, dispatchContextAndArgs);
    }

    public <T extends C99HATKernelBuilder<T>> String createCode(KernelCallGraph kernelCallGraph, T builder, Object... args) {
        return builder.build(config(), args);
    }

    @Override
    public void preMutate(MappableIface b) {
        switch (b.getState()) {
            case BufferState.NO_STATE:
            case BufferState.NEW_STATE:
            case BufferState.HOST_OWNED:
            case BufferState.DEVICE_VALID_HOST_HAS_COPY: {
                if (config().showState()) {
                    System.out.println("in preMutate state = " + b.getStateString() + " no action to take");
                }
                break;
            }
            case BufferState.DEVICE_OWNED: {
                backendBridge.getBufferFromDeviceIfDirty(b);// calls through FFI and might block when fetching from device
                if (config().showState()) {
                    System.out.print("in preMutate state = " + b.getStateString() + " we pulled from device ");
                }
                b.setState(BufferState.DEVICE_VALID_HOST_HAS_COPY);
                if (config().showState()) {
                    System.out.println("and switched to " + b.getStateString());
                }
                break;
            }
            default:
                throw new IllegalStateException("Not expecting this state ");
        }
    }

    @Override
    public void postMutate(MappableIface b) {
        if (config().showState()) {
            System.out.print("in postMutate state = " + b.getStateString() + " no action to take ");
        }
        if (b.getState() != BufferState.NEW_STATE) {
            b.setState(BufferState.HOST_OWNED);
        }
        if (config().showState()) {
            System.out.println("and switched to (or stayed on) " + b.getStateString());
        }
    }

    @Override
    public void preAccess(MappableIface b) {
        switch (b.getState()) {
            case BufferState.NO_STATE:
            case BufferState.NEW_STATE:
            case BufferState.HOST_OWNED:
            case BufferState.DEVICE_VALID_HOST_HAS_COPY: {
                if (config().showState()) {
                    System.out.println("in preAccess state = " + b.getStateString() + " no action to take");
                }
                break;
            }
            case BufferState.DEVICE_OWNED: {
                backendBridge.getBufferFromDeviceIfDirty(b);// calls through FFI and might block when fetching from device

                if (config().showState()) {
                    System.out.print("in preAccess state = " + b.getStateString() + " we pulled from device ");
                }
                b.setState(BufferState.DEVICE_VALID_HOST_HAS_COPY);
                if (config().showState()) {
                    System.out.println("and switched to " + b.getStateString());
                }
                break;
            }
            default:
                throw new IllegalStateException("Not expecting this state ");
        }
    }


    @Override
    public void postAccess(MappableIface b) {
        if (config().showState()) {
            System.out.println("in postAccess state = " + b.getStateString());
        }
    }
}
