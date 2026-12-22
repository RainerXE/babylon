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
package hat.backend.ffi;

import hat.buffer.Uniforms;
import hat.callgraph.KernelCallGraph;
import hat.codebuilders.C99HATKernelBuilder;
import hat.codetypes.TileType;
import hat.dialect.BinaryOpEnum;
import hat.types.BF16;
import hat.types.Tensor;
import jdk.incubator.code.Op;
import jdk.incubator.code.Value;
import jdk.incubator.code.dialect.core.CoreOp;
import jdk.incubator.code.dialect.java.ClassType;
import jdk.incubator.code.dialect.java.JavaOp;
import jdk.incubator.code.dialect.java.JavaType;
import jdk.incubator.code.dialect.java.PrimitiveType;
import optkl.FuncOpParams;
import optkl.OpHelper;
import optkl.OpHelper.Invoke;
import optkl.codebuilders.ScopedCodeBuilderContext;

import java.util.Arrays;
import java.util.List;
import java.util.function.Consumer;

final class MetalHATKernelBuilder extends C99HATKernelBuilder<MetalHATKernelBuilder> {
    private final boolean useShaderMath;

    MetalHATKernelBuilder(KernelCallGraph graph) {
        super(graph, new ScopedCodeBuilderContext(graph.lookup(), graph.callDag.entryPoint.funcOp()));
        useShaderMath = Arrays.stream(graph.callDag.entryPoint.method().getParameterTypes())
                .anyMatch(Uniforms.class::isAssignableFrom);
    }

    @Override
    public MetalHATKernelBuilder defines() {
        return emitText("""
                #include <metal_stdlib>
                using namespace metal;

                #define HAT_KERNEL kernel
                #define HAT_FUNC inline
                #define HAT_GLOBAL_MEM device
                #define HAT_LOCAL_MEM threadgroup
                #define BFLOAT16 short

                struct HatWorkItem {
                    uint3 globalId;
                    uint3 globalSize;
                    uint3 localId;
                    uint3 localSize;
                    uint3 groupId;
                    uint3 groupCount;
                    uint simdWidth;
                };

                #define HAT_GIX int(hat_work_item.globalId.x)
                #define HAT_GIY int(hat_work_item.globalId.y)
                #define HAT_GIZ int(hat_work_item.globalId.z)
                #define HAT_GSX int(hat_work_item.globalSize.x)
                #define HAT_GSY int(hat_work_item.globalSize.y)
                #define HAT_GSZ int(hat_work_item.globalSize.z)
                #define HAT_LIX int(hat_work_item.localId.x)
                #define HAT_LIY int(hat_work_item.localId.y)
                #define HAT_LIZ int(hat_work_item.localId.z)
                #define HAT_LSX int(hat_work_item.localSize.x)
                #define HAT_LSY int(hat_work_item.localSize.y)
                #define HAT_LSZ int(hat_work_item.localSize.z)
                #define HAT_BIX int(hat_work_item.groupId.x)
                #define HAT_BIY int(hat_work_item.groupId.y)
                #define HAT_BIZ int(hat_work_item.groupId.z)
                #define HAT_BSX int(hat_work_item.groupCount.x)
                #define HAT_BSY int(hat_work_item.groupCount.y)
                #define HAT_BSZ int(hat_work_item.groupCount.z)
                #define HAT_WRS int(hat_work_item.simdWidth)
                #define HAT_BARRIER threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)

                template<class T, size_t N>
                inline device T *hat_buffer_data(device T (&elements)[N]) {
                    return elements;
                }

                """)
                .when(useShaderMath, _ -> emitText("""
                        #pragma METAL fp math_mode(safe)
                        #pragma METAL fp contract(off)

                        // Keep the order and intermediate rounding of the Java shader vector methods.
                        inline float hat_shader_dot(float2 a, float2 b) {
                            return a.x * b.x + a.y * b.y;
                        }

                        inline float hat_shader_dot(float3 a, float3 b) {
                            return a.x * b.x + a.y * b.y + a.z * b.z;
                        }

                        inline float hat_shader_dot(float4 a, float4 b) {
                            return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                        }

                        template<typename V>
                        inline float hat_shader_length(V v) {
                            return precise::sqrt(hat_shader_dot(v, v));
                        }

                        template<typename V>
                        inline V hat_shader_normalize(V v) {
                            float squared = hat_shader_dot(v, v);
                            return squared > 0.0f ? v * (1.0f / precise::sqrt(squared)) : V(0.0f);
                        }

                        template<typename V, typename T>
                        inline V hat_shader_mix(V start, V end, T t) {
                            return start * (T(1.0f) - t) + end * t;
                        }

                        template<typename T>
                        inline T hat_shader_smoothstep(T edge0, T edge1, T value) {
                            T t = (value - edge0) / (edge1 - edge0);
                            t = select(clamp(t, T(0.0f), T(1.0f)), t, isnan(t));
                            return t * t * (T(3.0f) - T(2.0f) * t);
                        }

                        """))
                .when(!useShaderMath && !useS16Types() && !kernelCallGraph.accessedVecClasses.isEmpty(),
                        _ -> emitText("#pragma METAL fp contract(off)\n\n"))
                .when(useTensors(), _ -> emitText("""
                        #include <metal_simdgroup_matrix>

                        template<typename T>
                        inline device T *hat_matrix_tile(device T *data, uint row, uint column,
                                                         uint leading, bool columnMajor, uint displacement = 0) {
                            // HAT tensor arrays have an int element count. Keep the offset in elements.
                            uint offset = columnMajor ? column * leading + row : row * leading + column;
                            return data + (offset + displacement);
                        }

                        """))
                .when(useS16Types(), _ -> emitText("""
                        #pragma METAL fp math_mode(safe)
                        #pragma METAL fp contract(off)

                        struct F16_t {
                            half value;
                        };

                        #define F16_OF(value) F16_t{half(value)}
                        #define F16_TO_FLOAT_0(val) float((val)->value)
                        #define F16_TO_FLOAT_1(val) float((val).value)

                        """))
                .when(kernelCallGraph.accessedFP16Classes.stream().anyMatch(BF16.class::isAssignableFrom),
                        _ -> emitText("""
                                struct BF16_t {
                                    BFLOAT16 value;
                                };

                                inline BF16_t hat_bf16_of(float value) {
                                    const uint bits = as_type<uint>(value);
                                    // Round the discarded bits to nearest even, as in BF16.of(float).
                                    const uint rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
                                    const ushort encoding = ushort((rounded >> 16) | ((bits >> 16) & 0x8000u));
                                    return BF16_t{as_type<short>(encoding)};
                                }

                                inline BF16_t hat_bf16_of(short bits) {
                                    return BF16_t{bits};
                                }

                                inline short hat_bf16_bits(BF16_t value) {
                                    return value.value;
                                }

                                template<typename T>
                                inline short hat_bf16_bits(const device T *value) {
                                    return value->value;
                                }

                                inline short hat_bf16_bits(const threadgroup BF16_t *value) {
                                    return value->value;
                                }

                                inline short hat_bf16_bits(const thread BF16_t *value) {
                                    return value->value;
                                }

                                inline float hat_bf16_float(float value) {
                                    return value;
                                }

                                template<typename T>
                                inline float hat_bf16_float(T value) {
                                    return as_type<float>(uint(ushort(hat_bf16_bits(value))) << 16);
                                }

                                #define BF16_OF(val) hat_bf16_of(val)
                                #define BF16_TO_FLOAT_0(val) hat_bf16_float(val)
                                #define BF16_TO_FLOAT_1(val) hat_bf16_float(val)

                                // Each native operator rounds its result to bfloat; contraction is disabled above.
                                #if __METAL_VERSION__ >= 310
                                #define HAT_BF16_BINARY(lhs, op, rhs) \\
                                    BF16_t{as_type<short>(as_type<bfloat>(hat_bf16_bits(lhs)) op \\
                                            as_type<bfloat>(hat_bf16_bits(rhs)))}
                                #else
                                #define HAT_BF16_BINARY(lhs, op, rhs) \\
                                    hat_bf16_of(hat_bf16_float(lhs) op hat_bf16_float(rhs))
                                #endif

                                """))
                .when(useVectors(), _ -> emitText("""
                        // HAT vector views can begin at any scalar element.
                        template<typename Packed>
                        inline device Packed &hat_vector_at(device float *elements) {
                            return *reinterpret_cast<device Packed *>(elements);
                        }

                        template<typename Packed>
                        inline threadgroup Packed &hat_vector_at(threadgroup float *elements) {
                            return *reinterpret_cast<threadgroup Packed *>(elements);
                        }

                        template<typename Packed>
                        inline thread Packed &hat_vector_at(thread float *elements) {
                            return *reinterpret_cast<thread Packed *>(elements);
                        }

                        #define HAT_VECTOR_DATA_0(addr) hat_buffer_data((addr)->array)
                        #define HAT_VECTOR_DATA_1(addr) ((addr).array)
                        #define HAT_VECTOR_AT(N, addr, index, local) \
                            hat_vector_at<packed_float##N>(HAT_VECTOR_DATA_##local(addr) + (index))
                        #define VLOADN(N, addr, index, local) float##N(HAT_VECTOR_AT(N, addr, index, local))
                        #define VSTOREN(N, addr, index, local, val) \
                            (HAT_VECTOR_AT(N, addr, index, local) = packed_float##N(val))
                        #define VECTOR_OF2(type, x, y) type##2(x, y)
                        #define VECTOR_OF3(type, x, y, z) type##3(x, y, z)
                        #define VECTOR_OF4(type, x, y, z, w) type##4(x, y, z, w)
                        #define VSELECT_LOAD(vec, lane) ((vec).lane)
                        #define VSELECT_STORE(vec, lane, val) ((vec).lane = (val))

                        """));
    }

    @Override
    protected void kernelParameters(List<FuncOpParams.Info> parameters) {
        commaNlSeparated(parameters, parameter -> {
            if (parameter.isPrimitive()) {
                keyword("constant").sp().type((JavaType) parameter.javaType)
                        .sp().ampersand().varName(parameter.varOp);
            } else {
                declareParam(parameter);
            }
            sp().emitText("[[buffer(" + parameter.idx + ")]]");
        });
        if (!parameters.isEmpty()) {
            comma().nl();
        }
        commaNlSeparated(List.of(
                "uint3 hat_global_id [[thread_position_in_grid]]",
                "uint3 hat_global_size [[threads_per_grid]]",
                "uint3 hat_local_id [[thread_position_in_threadgroup]]",
                "uint3 hat_local_size [[threads_per_threadgroup]]",
                "uint3 hat_group_id [[threadgroup_position_in_grid]]",
                "uint3 hat_group_count [[threadgroups_per_grid]]",
                "uint hat_simd_width [[threads_per_simdgroup]]"), this::emitText);
    }

    @Override
    protected void kernelBody() {
        emitText("const HatWorkItem hat_work_item = {hat_global_id, hat_global_size, "
                + "hat_local_id, hat_local_size, hat_group_id, hat_group_count, hat_simd_width};").nl();
        super.kernelBody();
    }

    @Override
    protected void functionParameters(List<FuncOpParams.Info> parameters) {
        super.functionParameters(parameters);
        if (!parameters.isEmpty()) {
            comma().nl();
        }
        emitText("thread const HatWorkItem &hat_work_item");
    }

    @Override
    protected void generateFunctionCall(Invoke invoke) {
        if (invoke.targetMethodModelOrNull() == null) {
            throw new UnsupportedOperationException("Metal requires a reflected function: " + invoke.name());
        }
        funcName(invoke.op()).paren(_ -> {
            commaSpaceSeparated(invoke.op().operands(), operand -> recurseResultOrThrow(operand));
            if (!invoke.op().operands().isEmpty()) {
                comma().sp();
            }
            id("hat_work_item");
        });
    }

    @Override
    protected void shaderVectorConstructor(String vectorType, Runnable arguments) {
        type(vectorType).paren(_ -> arguments.run());
    }

    @Override
    protected String shaderMathFunction(String name) {
        return switch (name) {
            case "powr" -> "fast::powr";
            case "toRawIntBits" -> "as_type<int>";
            case "fromIntBits" -> "as_type<float>";
            case "dot", "length", "normalize", "mix", "smoothstep" -> useShaderMath ? "hat_shader_" + name : name;
            case "sqrt", "sin", "cos", "pow", "exp", "log", "atan", "atan2" -> useShaderMath ? "precise::" + name : name;
            default -> name;
        };
    }

    @Override
    protected void bufferArrayReference(Runnable field) {
        id("hat_buffer_data").paren(_ -> field.run());
    }

    @Override
    protected String mapMathIntrinsic(String name) {
        return switch (name) {
            case "maxf", "maxf16" -> "fmax";
            case "minf", "minf16" -> "fmin";
            case "min" -> "min";
            case "sqrtf" -> "sqrt";
            case "cosf", "native_cosf" -> "cos";
            case "sinf", "native_sinf" -> "sin";
            case "tanf", "native_tanf" -> "tan";
            case "expf", "expf16", "native_exp" -> "exp";
            default -> throw new UnsupportedOperationException("Unsupported Metal math operation: " + name);
        };
    }

    @Override
    protected MetalHATKernelBuilder atomicInc(Op.Result instance, String name) {
        throw new UnsupportedOperationException("Metal does not support HAT atomics");
    }

    @Override
    protected MetalHATKernelBuilder hatBinaryVectorOp(Invoke invoke) {
        return paren(_ -> {
            recurseResultOrThrow(invoke.op().operands().getFirst());
            sp().id(BinaryOpEnum.of(invoke.op()).symbol()).sp();
            recurseResultOrThrow(invoke.op().operands().get(1));
        });
    }

    @Override
    protected MetalHATKernelBuilder varOpForVectors(CoreOp.VarOp varOp) {
        if (!(varOp.varValueType() instanceof PrimitiveType)) {
            keyword("auto").sp().varName(varOp).assign()
                    .recurseResultOrThrow(varOp.operands().getFirst());
        }
        return self();
    }

    @Override
    protected MetalHATKernelBuilder varOpForNarrowType(CoreOp.VarOp varOp) {
        var type = (Class<?>) OpHelper.classTypeToTypeOrThrow(
                scopedCodeBuilderContext().lookup(), (ClassType) varOp.varValueType());
        return f16OrBF16(type).sp().varName(varOp).assign()
                .recurseResultOrThrow(varOp.operands().getFirst());
    }

    @Override
    public MetalHATKernelBuilder hatF16BinaryOp(Invoke invoke, Class<?> float16Class) {
        if (!BF16.class.isAssignableFrom(float16Class)) {
            return super.hatF16BinaryOp(invoke, float16Class);
        }

        var operands = invoke.op().operands();
        String operator = matchSymbol(invoke.name());
        if (!invoke.name().equals("div") && operands.stream().noneMatch(operand -> operand.type().equals(JavaType.FLOAT))) {
            return id("HAT_BF16_BINARY").paren(_ -> {
                recurseResultOrThrow(operands.getFirst()).comma().sp().id(operator).comma().sp();
                recurseResultOrThrow(operands.get(1));
            });
        }
        return id(BF16_OF).paren(_ -> {
            id("hat_bf16_float").paren(_ -> recurseResultOrThrow(operands.getFirst()));
            sp().id(operator).sp();
            id("hat_bf16_float").paren(_ -> recurseResultOrThrow(operands.get(1)));
        });
    }

    @Override
    protected MetalHATKernelBuilder aggregateInitializer(Consumer<MetalHATKernelBuilder> typeBuilder,
                                                         Consumer<MetalHATKernelBuilder> valueBuilder) {
        typeBuilder.accept(self());
        return brace(_ -> id("half").paren(valueBuilder));
    }

    @Override
    protected MetalHATKernelBuilder varOpTile(CoreOp.VarOp varOp) {
        throw new UnsupportedOperationException("Metal does not support HAT tiles");
    }

    @Override
    protected MetalHATKernelBuilder tileDeviceKernelDeclaration(TileType type) {
        throw new UnsupportedOperationException("Metal does not support HAT tiles");
    }

    @Override
    protected MetalHATKernelBuilder hatTileAlignOperation(Invoke invoke) {
        throw new UnsupportedOperationException("Metal does not support HAT tiles");
    }

    @Override
    public MetalHATKernelBuilder varOp(CoreOp.VarOp varOp) {
        // Tensor layout descriptors are compile-time metadata, including when saved to a local.
        if (OpHelper.isAssignable(scopedCodeBuilderContext().lookup(), varOp.varValueType(), Tensor.Access.class)) {
            return this;
        }
        return super.varOp(varOp);
    }

    @Override
    protected MetalHATKernelBuilder hatTensorCreateOperation(Invoke invoke) {
        var variable = (CoreOp.VarOp) invoke.opFromOnlyUseOrNull();
        var operands = invoke.op().operands();
        String fragmentType;
        Value shape;
        if (operands.isEmpty()) {
            shape = findShape(variable.result(), variable.result());
            fragmentType = switch (findLoadVariance(variable.result(), variable)) {
                case "loadF16" -> "simdgroup_half8x8";
                case "loadBF16" -> "simdgroup_bfloat8x8";
                case null, default -> throw new UnsupportedOperationException("Metal tensor inputs must be FP16 or BF16");
            };
        } else {
            shape = operands.getFirst();
            if (!(operands.get(1).declaringElement() instanceof CoreOp.ConstantOp type)
                    || !JavaType.FLOAT.equals(type.value())) {
                throw new UnsupportedOperationException("Metal tensor accumulators must use float.class");
            }
            fragmentType = "simdgroup_float8x8";
        }
        if (shape == null || !obtainShapeTensor(shape).equals(List.of(8, 8, 8))) {
            throw new UnsupportedOperationException("Metal tensor fragments require shape(8, 8, 8)");
        }
        return id(fragmentType).sp().varName(variable);
    }

    @Override
    protected MetalHATKernelBuilder hatTensorFill(Invoke invoke) {
        var operands = invoke.op().operands();
        return recurseResultOrThrow(operands.getFirst()).assign()
                .id("make_filled_simdgroup_matrix<float, 8, 8>")
                .paren(_ -> recurseResultOrThrow(operands.get(1)));
    }

    @Override
    protected MetalHATKernelBuilder hatTensorMMA(Invoke invoke) {
        return id("simdgroup_multiply_accumulate")
                .paren(_ -> commaSpaceSeparated(invoke.op().operands(), this::recurseResultOrThrow));
    }

    private boolean tensorColumnMajor(List<Value> operands) {
        if (operands.size() <= INDEX_ACCESS) {
            return false;
        }
        var type = operands.get(INDEX_ACCESS).type();
        var lookup = scopedCodeBuilderContext().lookup();
        if (OpHelper.isAssignable(lookup, type, Tensor.ColumMajor.class)) {
            return true;
        }
        if (OpHelper.isAssignable(lookup, type, Tensor.RowMajor.class)) {
            return false;
        }
        throw new UnsupportedOperationException("Metal tensor operations require a row-major or column-major layout");
    }

    private MetalHATKernelBuilder tensorTileAddress(List<Value> operands, Value leadingDimension,
                                                     boolean columnMajor, String elementType) {
        Value row = operands.get(INDEX_ROW);
        Value column = operands.get(INDEX_COL);
        Value contiguous = columnMajor ? row : column;
        // Keep the displacement separate so successive fragments share the same base calculation.
        var add = contiguous.declaringElement() instanceof JavaOp.AddOp increment ? increment : null;
        return id("hat_matrix_tile").paren(_ -> {
            id("reinterpret_cast<device " + elementType + " *>").paren(_ ->
                    id("hat_buffer_data").paren(_ -> recurseResultOrThrow(operands.getFirst()).rarrow().id(ARRAY)));
            comma().sp().recurseResultOrThrow(columnMajor && add != null ? add.lhsOperand() : row);
            comma().sp().recurseResultOrThrow(!columnMajor && add != null ? add.lhsOperand() : column);
            comma().sp().recurseResultOrThrow(leadingDimension);
            comma().sp().id(Boolean.toString(columnMajor));
            if (add != null) {
                comma().sp().recurseResultOrThrow(add.rhsOperand());
            }
        });
    }

    @Override
    protected MetalHATKernelBuilder hatTensorLoad(Invoke invoke) {
        var operands = invoke.op().operands();
        var stride = operands.get(INDEX_LDD);
        boolean columnMajor = tensorColumnMajor(operands);
        String elementType = invoke.name().equals("loadBF16") ? "bfloat" : "half";
        return id("simdgroup_load").paren(_ -> {
            varName(findTensorVarOp(invoke)).comma().sp();
            tensorTileAddress(operands, stride, columnMajor, elementType);
            comma().sp().recurseResultOrThrow(stride).comma().sp().id("ulong2(0)");
            comma().sp().id(Boolean.toString(columnMajor));
        });
    }

    @Override
    protected MetalHATKernelBuilder hatTensorStore(Invoke invoke) {
        var operands = invoke.op().operands();
        var stride = operands.get(4);
        boolean columnMajor = tensorColumnMajor(operands);
        return id("simdgroup_store").paren(_ -> {
            recurseResultOrThrow(operands.get(3)).comma().sp();
            tensorTileAddress(operands, stride, columnMajor, "float");
            comma().sp().recurseResultOrThrow(stride).comma().sp().id("ulong2(0)");
            comma().sp().id(Boolean.toString(columnMajor));
        });
    }
}
