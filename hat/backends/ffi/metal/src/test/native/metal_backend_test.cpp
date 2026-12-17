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

#include "metal_backend.h"
#include "shared.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string_view>

namespace {

constexpr char Source[] = R"(
#include <metal_stdlib>
using namespace metal;

struct IntArray {
    int length;
    int data[37];
};

kernel void squares(device IntArray &values [[buffer(0)]],
                    uint index [[thread_position_in_grid]]) {
    values.data[index] *= values.data[index];
}

kernel void add_to_aliases(device IntArray &first [[buffer(0)]],
                           device IntArray &second [[buffer(1)]],
                           uint index [[thread_position_in_grid]]) {
    first.data[index] += 2;
    second.data[index] += 3;
}

kernel void scalars(device IntArray &output [[buffer(0)]],
                    constant char &byte_value [[buffer(1)]],
                    constant short &short_value [[buffer(2)]],
                    constant ushort &char_value [[buffer(3)]],
                    constant long &long_value [[buffer(4)]],
                    constant float &float_value [[buffer(5)]],
                    constant bool &boolean_value [[buffer(6)]],
                    uint3 position [[thread_position_in_grid]]) {
    if (all(position == uint3(1))) {
        output.data[0] = byte_value;
        output.data[1] = short_value;
        output.data[2] = char_value;
        output.data[3] = int(long_value >> 32);
        output.data[4] = int(float_value * 4.0f);
        output.data[5] = boolean_value ? 1 : 0;
    }
}

kernel void grid(const device IntArray &input [[buffer(0)]],
                 device IntArray &output [[buffer(1)]],
                 constant int &increment [[buffer(2)]],
                 uint2 position [[thread_position_in_grid]]) {
    uint index = position.y * 3 + position.x;
    if (index < uint(output.length)) {
        output.data[index] = input.data[index] * input.data[index] + increment;
    }
}
)";

using Device = std::unique_ptr<MetalDevice, decltype(&hat_metal_release_device)>;
using Kernel = std::unique_ptr<MetalKernel, decltype(&hat_metal_release_kernel)>;

void check(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

Device device() {
    Device result(hat_metal_create_device(), hat_metal_release_device);
    if (!result) {
        throw std::runtime_error(hat_metal_last_error());
    }
    return result;
}

Kernel compile(MetalDevice *device, const char *name) {
    Kernel result(hat_metal_compile(device, Source, name), hat_metal_release_kernel);
    if (!result) {
        throw std::runtime_error(hat_metal_last_error());
    }
    return result;
}

template <std::size_t Elements>
struct HostIntArray {
    int length;
    std::array<int, Elements> data{};
    BufferState state{};

    explicit HostIntArray(int length = Elements) : length(length) {
        state.magic1 = state.magic2 = BufferState::MAGIC;
        state.ptr = this;
        state.length = offsetof(HostIntArray, state);
        state.state = BufferState::NEW_STATE;
    }
};

using IntArray = HostIntArray<37>;

template <std::size_t Elements>
KernelArg buffer_arg(unsigned index, HostIntArray<Elements> &buffer, unsigned char access) {
    KernelArg result{};
    result.idx = index;
    result.variant = '&';
    result.value.buffer = {&buffer, sizeof(buffer), access};
    return result;
}

template <std::size_t Size>
struct Arguments {
    unsigned argc = Size;
    unsigned char padding[12]{};
    KernelArg argv[Size]{};

    explicit Arguments(DispatchContext &context) {
        argv[0].variant = '&';
        argv[0].value.buffer = {&context, sizeof(context), RO_BYTE};
        static_assert(offsetof(Arguments, argv) == offsetof(ArgArray_s, argv));
    }

    const ArgArray_s *get() const {
        return reinterpret_cast<const ArgArray_s *>(this);
    }
};

void test_compile_errors() {
    auto gpu = device();
    Kernel invalid(hat_metal_compile(gpu.get(), "invalid shader", "squares"),
                   hat_metal_release_kernel);
    check(!invalid, "Invalid source unexpectedly compiled");
    check(std::string_view(hat_metal_last_error()).find("compil") != std::string_view::npos,
          "Invalid source produced no compiler diagnostic");

    Kernel missing(hat_metal_compile(gpu.get(), Source, "missing_kernel"),
                   hat_metal_release_kernel);
    check(!missing, "A missing entry point unexpectedly compiled");
    check(std::string_view(hat_metal_last_error()).find("missing_kernel") != std::string_view::npos,
          "The diagnostic omitted the missing entry point");

    auto valid = compile(gpu.get(), "squares");
    check(hat_metal_last_error()[0] == '\0', "Compilation left a stale diagnostic");
}

void test_one_dimensional_dispatch() {
    auto gpu = device();
    auto kernel = compile(gpu.get(), "squares");
    IntArray array;
    for (int i = 0; i < array.length; i++) {
        array.data[i] = i - 10;
    }

    DispatchContext dispatch{};
    dispatch.dimensions = 1;
    dispatch.gsx = array.length;
    dispatch.gsy = dispatch.gsz = 1;
    Arguments<2> args(dispatch);
    args.argv[1] = buffer_arg(1, array, RW_BYTE);

    bool ok = hat_metal_dispatch(kernel.get(), args.get());
    check(ok, hat_metal_last_error());
    for (int i = 0; i < array.length; i++) {
        check(array.data[i] == (i - 10) * (i - 10), "Wrong result in 1D dispatch");
    }

    array.data[0] = -7;
    // AccessType.NA is the Java code for an unspecified accessor.
    args.argv[1] = buffer_arg(1, array, 1);
    ok = hat_metal_dispatch(kernel.get(), args.get());
    check(ok, hat_metal_last_error());
    check(array.data[0] == 49 && array.data[1] == 6561, "Repeated dispatch missed a host update");
}

void test_two_dimensional_dispatch() {
    auto gpu = device();
    auto kernel = compile(gpu.get(), "grid");
    IntArray input(6);
    IntArray output(6);
    input.data = {1, 2, 3, 4, 5, 6};
    output.data.fill(-1);

    DispatchContext dispatch{};
    dispatch.dimensions = 2;
    dispatch.gsx = 3;
    dispatch.gsy = 2;
    dispatch.gsz = 1;
    dispatch.lsx = dispatch.lsy = 2;
    dispatch.lsz = 1;
    Arguments<4> args(dispatch);
    args.argv[1] = buffer_arg(1, input, RO_BYTE);
    args.argv[2] = buffer_arg(2, output, WO_BYTE);
    args.argv[3].idx = 3;
    args.argv[3].variant = 'I';
    args.argv[3].value.s32 = 1;

    bool ok = hat_metal_dispatch(kernel.get(), args.get());
    check(ok, hat_metal_last_error());
    constexpr std::array expected{2, 5, 10, 17, 26, 37};
    for (std::size_t i = 0; i < expected.size(); i++) {
        check(output.data[i] == expected[i], "Wrong result in 2D dispatch");
        check(input.data[i] == int(i) + 1, "Read-only input was changed");
    }
    check(output.length == 6 && output.data[6] == -1, "Output copy lost its header or tail");
    check(output.state.ok(), "Output copy overwrote the buffer state");
}

void test_scalar_bindings() {
    auto gpu = device();
    auto kernel = compile(gpu.get(), "scalars");
    IntArray output(6);
    output.data.fill(-1);

    DispatchContext dispatch{};
    dispatch.dimensions = 3;
    dispatch.gsx = dispatch.gsy = dispatch.gsz = 2;
    Arguments<8> args(dispatch);
    args.argv[1] = buffer_arg(1, output, WO_BYTE);
    args.argv[2].variant = 'B';
    args.argv[2].value.s8 = static_cast<u8_t>(-7);
    args.argv[3].variant = 'S';
    args.argv[3].value.s16 = -300;
    args.argv[4].variant = 'C';
    args.argv[4].value.u16 = 65000;
    args.argv[5].variant = 'J';
    args.argv[5].value.s64 = 0x1234'0000'0002L;
    args.argv[6].variant = 'F';
    args.argv[6].value.f32 = -2.25f;
    args.argv[7].variant = 'Z';
    args.argv[7].value.z1 = true;
    for (unsigned index = 2; index < args.argc; index++) {
        args.argv[index].idx = index;
    }

    bool ok = hat_metal_dispatch(kernel.get(), args.get());
    check(ok, hat_metal_last_error());
    constexpr std::array expected{-7, -300, 65000, 0x1234, -9, 1};
    check(std::equal(expected.begin(), expected.end(), output.data.begin()),
          "Scalar bindings or the 3D grid did not reach the kernel correctly");
}

void test_aliased_arguments() {
    auto gpu = device();
    auto kernel = compile(gpu.get(), "add_to_aliases");
    IntArray array(1);
    array.data[0] = 17;

    DispatchContext dispatch{};
    dispatch.dimensions = dispatch.gsx = dispatch.gsy = dispatch.gsz = 1;
    Arguments<3> args(dispatch);
    args.argv[1] = buffer_arg(1, array, RO_BYTE);
    args.argv[2] = buffer_arg(2, array, RW_BYTE);

    bool ok = hat_metal_dispatch(kernel.get(), args.get());
    check(ok, hat_metal_last_error());
    check(array.data[0] == 22, "Aliased arguments did not share GPU storage");

    IntArray other(1);
    other.data[0] = 100;
    args.argv[1] = buffer_arg(1, array, RW_BYTE);
    args.argv[2] = buffer_arg(2, other, RW_BYTE);
    ok = hat_metal_dispatch(kernel.get(), args.get());
    check(ok, hat_metal_last_error());
    check(array.data[0] == 24 && other.data[0] == 103, "Distinct arguments shared stale staging");
}

void test_repeated_dispatch() {
    auto gpu = device();
    auto kernel = compile(gpu.get(), "add_to_aliases");
    using Storage = std::unique_ptr<void, decltype(&hat_metal_release_shared_buffer)>;
    Storage storage(hat_metal_allocate_shared_buffer(gpu.get(), sizeof(IntArray), alignof(IntArray)),
                    hat_metal_release_shared_buffer);
    check(bool(storage), "Could not allocate shared Metal storage");
    auto &shared = *new (storage.get()) IntArray(36);
    IntArray staged(36);

    DispatchContext dispatch{};
    dispatch.dimensions = 1;
    dispatch.gsx = 36;
    Arguments<3> args(dispatch);
    for (auto *array : {&shared, &staged}) {
        array->data.fill(11);
        args.argv[1] = buffer_arg(1, *array, RO_BYTE);
        args.argv[2] = buffer_arg(2, *array, RW_BYTE);

        check(!hat_metal_dispatch_repeated(kernel.get(), args.get(), 0), "Accepted zero repetitions");
        check(!hat_metal_dispatch_repeated(kernel.get(), args.get(), -1), "Accepted negative repetitions");
        check(std::all_of(array->data.begin(), array->data.end(), [](int value) { return value == 11; }),
              "A rejected batch changed its output");

        bool ok = hat_metal_dispatch_repeated(kernel.get(), args.get(), 8);
        check(ok, hat_metal_last_error());
        check(std::all_of(array->data.begin(), array->data.begin() + 36,
                          [](int value) { return value == 51; }), "A repeat did not see the previous GPU write");
        check(array->data[36] == 11 && array->state.ok(), "A batch changed the tail or footer");
    }
}

void test_batch_dispatch() {
    auto gpu = device();
    auto grid = compile(gpu.get(), "grid");
    auto square = compile(gpu.get(), "squares");
    using Batch = std::unique_ptr<MetalBatch, decltype(&hat_metal_release_batch)>;
    Batch batch(hat_metal_begin_batch(gpu.get()), hat_metal_release_batch);
    check(bool(batch), hat_metal_last_error());

    IntArray input1(6), input2(6), output1(6), output2(6);
    input1.data.fill(2);
    input2.data.fill(4);
    output1.data.fill(-1);
    output2.data.fill(-1);
    DispatchContext dispatch{};
    dispatch.dimensions = 2;
    dispatch.gsx = 3;
    dispatch.gsy = 2;
    Arguments<4> args(dispatch);
    args.argv[1] = buffer_arg(1, input1, RO_BYTE);
    args.argv[2] = buffer_arg(2, output1, WO_BYTE);
    args.argv[3].idx = 3;
    args.argv[3].variant = 'I';
    args.argv[3].value.s32 = 3;
    check(hat_metal_append_batch(batch.get(), grid.get(), args.get()), hat_metal_last_error());
    args.argv[1] = buffer_arg(1, input2, RO_BYTE);
    args.argv[2] = buffer_arg(2, output2, WO_BYTE);
    args.argv[3].value.s32 = 5;
    check(hat_metal_append_batch(batch.get(), grid.get(), args.get()), hat_metal_last_error());

    dispatch.dimensions = 1;
    dispatch.gsx = 4;
    Arguments<2> followup(dispatch);
    followup.argv[1] = buffer_arg(1, output1, RW_BYTE);
    check(hat_metal_append_batch(batch.get(), square.get(), followup.get()), hat_metal_last_error());
    check(output1.data[0] == -1 && output2.data[0] == -1, "Encoding submitted an unfinished batch");
    check(hat_metal_submit_batch(batch.get()), hat_metal_last_error());
    for (int i = 0; i < 6; i++) {
        check(output1.data[i] == (i < 4 ? 49 : 7), "Wrong grid or staged dependency in first output");
        check(output2.data[i] == 21, "Wrong buffers or scalar in second output");
    }
    check(output1.data[6] == -1 && output2.data[6] == -1, "Batch overwrote a tail");
    check(!hat_metal_submit_batch(batch.get()), "Submitted the same batch twice");

    batch.reset(hat_metal_begin_batch(gpu.get()));
    check(bool(batch), hat_metal_last_error());
    check(hat_metal_append_batch(batch.get(), square.get(), followup.get()), hat_metal_last_error());
    check(!hat_metal_append_batch(batch.get(), square.get(), nullptr), "Accepted an invalid batch entry");
    check(!hat_metal_submit_batch(batch.get()), "Submitted a rejected batch");
    batch.reset();
    check(output1.data[0] == 49, "A rejected batch executed its earlier launch");
}

void test_staging_reuse() {
    auto gpu = device();
    auto grid = compile(gpu.get(), "grid");
    auto squares = compile(gpu.get(), "squares");
    DispatchContext dispatch{};
    dispatch.dimensions = 2;
    dispatch.gsx = 3;
    dispatch.gsy = 2;
    dispatch.gsz = 1;
    Arguments<4> args(dispatch);
    args.argv[3].idx = 3;
    args.argv[3].variant = 'I';

    auto check_grid = [&](auto &input, auto &output, int bias) {
        for (int i = 0; i < 6; i++) {
            input.data[i] = bias - i;
        }
        output.data.fill(-bias);
        args.argv[1] = buffer_arg(1, input, RO_BYTE);
        args.argv[2] = buffer_arg(2, output, WO_BYTE);
        args.argv[3].value.s32 = bias;
        bool ok = hat_metal_dispatch(grid.get(), args.get());
        check(ok, hat_metal_last_error());
        for (int i = 0; i < 6; i++) {
            check(output.data[i] == (bias - i) * (bias - i) + bias,
                  "Staging did not reflect the latest host input and scalar");
        }
        check(output.length == 6 && output.data[6] == -bias && output.data.back() == -bias,
              "Staging changed the output header or unwritten elements");
        check(output.state.ok(), "Staging overwrote the buffer state");
    };

    IntArray input(6), output(6);
    check_grid(input, output, 9);
    check_grid(input, output, 13);

    // A second kernel on the same queue uses the first staging slot.
    DispatchContext one{};
    one.dimensions = one.gsx = one.gsy = one.gsz = 1;
    Arguments<2> square_args(one);
    square_args.argv[1] = buffer_arg(1, output, RW_BYTE);
    int old = output.data[0];
    bool ok = hat_metal_dispatch(squares.get(), square_args.get());
    check(ok, hat_metal_last_error());
    check(output.data[0] == old * old, "A second kernel used stale staging data");

    auto large = std::make_unique<HostIntArray<131072>>(6);
    check_grid(input, *large, 17);
    HostIntArray<73> resized(6);
    check_grid(resized, output, 19);
    check_grid(input, output, 23);

    // Rejection after visiting both buffer slots must leave output on the host intact.
    args.argv[3].variant = 'D';
    output.data[0] = -51;
    check(!hat_metal_dispatch(grid.get(), args.get()), "Accepted an unsupported scalar");
    check(output.data[0] == -51, "A rejected dispatch wrote back cached staging");
    args.argv[3].variant = 'I';
    check_grid(input, output, 29);
}

void test_shared_buffers() {
    auto gpu = device();
    auto grid = compile(gpu.get(), "grid");
    auto aliases = compile(gpu.get(), "add_to_aliases");

    check(hat_metal_allocate_shared_buffer(gpu.get(), 0, alignof(IntArray)) == nullptr,
          "The shared allocator accepted an empty buffer");
    check(hat_metal_allocate_shared_buffer(gpu.get(), sizeof(IntArray), 3) == nullptr,
          "The shared allocator accepted an invalid alignment");
    check(hat_metal_allocate_shared_buffer(gpu.get(), std::numeric_limits<size_t>::max(), alignof(IntArray)) == nullptr,
          "The shared allocator accepted a buffer beyond the device limit");

    using Storage = std::unique_ptr<void, decltype(&hat_metal_release_shared_buffer)>;
    Storage left(hat_metal_allocate_shared_buffer(gpu.get(), sizeof(IntArray), alignof(IntArray)),
                 hat_metal_release_shared_buffer);
    Storage right(hat_metal_allocate_shared_buffer(gpu.get(), sizeof(IntArray), alignof(IntArray)),
                  hat_metal_release_shared_buffer);
    check(left && right, "Could not allocate shared Metal buffers");
    constexpr size_t large_size = 4 * 1024 * 1024 + 64;
    Storage large(hat_metal_allocate_shared_buffer(gpu.get(), large_size, alignof(IntArray)),
                  hat_metal_release_shared_buffer);
    check(large && hat_metal_is_shared_buffer(large.get(), large_size), "Missing large shared allocation");
    check(!hat_metal_is_shared_buffer(large.get(), large_size - 1), "Accepted the wrong large buffer size");
    check(static_cast<const unsigned char *>(large.get())[large_size - 1] == 0,
          "The end of the large allocation was not initialized to zero");
    check(hat_metal_is_shared_buffer(left.get(), sizeof(IntArray)), "Missing shared allocation");
    check(!hat_metal_is_shared_buffer(left.get(), sizeof(IntArray) - 1), "Accepted the wrong shared buffer size");
    check(std::all_of(static_cast<const unsigned char *>(left.get()),
                      static_cast<const unsigned char *>(left.get()) + sizeof(IntArray),
                      [](unsigned char value) { return value == 0; }),
          "Shared storage was not initialized to zero");

    auto &input = *new (left.get()) IntArray(6);
    auto &output = *new (right.get()) IntArray(6);
    IntArray ordinary(6);
    check(!hat_metal_is_shared_buffer(&ordinary, sizeof(ordinary)), "Accepted an ordinary address as Metal storage");

    DispatchContext dispatch{};
    dispatch.dimensions = 2;
    dispatch.gsx = 3;
    dispatch.gsy = 2;
    dispatch.gsz = 1;
    Arguments<4> args(dispatch);
    args.argv[3].idx = 3;
    args.argv[3].variant = 'I';
    args.argv[3].value.s32 = 7;

    // Both the kernel and CPU-visible buffers survive release of the device handle.
    gpu.reset();
    auto check_grid = [&](IntArray &src, IntArray &dst, int initial) {
        for (int i = 0; i < 6; i++) {
            src.data[i] = initial - i;
        }
        dst.data.fill(-1);
        args.argv[1] = buffer_arg(1, src, RO_BYTE);
        args.argv[2] = buffer_arg(2, dst, WO_BYTE);
        bool ok = hat_metal_dispatch(grid.get(), args.get());
        check(ok, hat_metal_last_error());
        for (int i = 0; i < 6; i++) {
            check(dst.data[i] == (initial - i) * (initial - i) + 7, "Incorrect shared buffer result");
        }
        check(dst.data[6] == -1 && dst.state.ok(), "A shared dispatch changed the tail or footer");
    };
    check_grid(input, output, 9);
    check_grid(input, output, 13);
    check_grid(ordinary, output, 17);
    check_grid(input, ordinary, 19);

    DispatchContext one{};
    one.dimensions = one.gsx = one.gsy = one.gsz = 1;
    Arguments<3> alias_args(one);
    alias_args.argv[1] = buffer_arg(1, output, RO_BYTE);
    alias_args.argv[2] = buffer_arg(2, output, RW_BYTE);
    int before = output.data[0];
    bool ok = hat_metal_dispatch(aliases.get(), alias_args.get());
    check(ok, hat_metal_last_error());
    check(output.data[0] == before + 5, "Aliased arguments did not share the same Metal allocation");

    void *released = right.get();
    right.reset();
    check(!hat_metal_is_shared_buffer(released, sizeof(IntArray)), "Released Metal storage remained registered");
    released = large.get();
    large.reset();
    check(!hat_metal_is_shared_buffer(released, large_size), "Released large Metal storage remained registered");
}

void test_concurrent_dispatch() {
    auto gpu = device();
    auto kernel = compile(gpu.get(), "squares");
    std::promise<void> start;
    auto ready = start.get_future().share();

    auto run = [&](int initial, bool shared) {
        std::unique_ptr<void, decltype(&hat_metal_release_shared_buffer)>
                storage(nullptr, hat_metal_release_shared_buffer);
        if (shared) {
            storage.reset(hat_metal_allocate_shared_buffer(gpu.get(), sizeof(IntArray), alignof(IntArray)));
            check(bool(storage), "Could not allocate shared storage for a concurrent dispatch");
        }
        IntArray ordinary;
        IntArray &array = storage ? *new (storage.get()) IntArray : ordinary;
        DispatchContext dispatch{};
        dispatch.dimensions = 1;
        dispatch.gsx = array.length;
        dispatch.gsy = dispatch.gsz = 1;
        Arguments<2> args(dispatch);
        args.argv[1] = buffer_arg(1, array, RW_BYTE);
        ready.wait();
        for (int iteration = 0; iteration < 16; iteration++) {
            int value = initial + iteration;
            array.data.fill(value);
            bool ok = hat_metal_dispatch(kernel.get(), args.get());
            check(ok, hat_metal_last_error());
            check(std::all_of(array.data.begin(), array.data.end(), [value](int result) {
                return result == value * value;
            }), "Concurrent dispatches shared storage or returned before completion");
        }
    };

    auto first = std::async(std::launch::async, run, 11, false);
    auto second = std::async(std::launch::async, run, 71, false);
    auto third = std::async(std::launch::async, run, 21, true);
    auto fourth = std::async(std::launch::async, run, 91, true);
    start.set_value();
    first.get();
    second.get();
    third.get();
    fourth.get();
}

void test_invalid_dispatch() {
    auto gpu = device();
    auto kernel = compile(gpu.get(), "squares");
    IntArray array;
    array.data[0] = -2;

    DispatchContext dispatch{};
    dispatch.dimensions = 1;
    dispatch.gsy = dispatch.gsz = 1;
    Arguments<2> args(dispatch);
    args.argv[1] = buffer_arg(1, array, RW_BYTE);

    check(!hat_metal_dispatch(kernel.get(), args.get()), "Accepted an empty grid");
    check(std::string_view(hat_metal_last_error()).find("grid") != std::string_view::npos,
          "Missing diagnostic for an empty grid");
    check(array.data[0] == -2, "A rejected dispatch changed the host buffer");

    dispatch.gsx = 37;
    dispatch.lsx = 100000;
    dispatch.lsy = dispatch.lsz = 1;
    check(!hat_metal_dispatch(kernel.get(), args.get()), "Accepted an oversized threadgroup");

    dispatch.lsx = 4;
    dispatch.tlx = 2;
    check(!hat_metal_dispatch(kernel.get(), args.get()), "Accepted a tile dispatch");
    dispatch.tlx = 0;
    dispatch.wsx = 1;
    check(!hat_metal_dispatch(kernel.get(), args.get()), "Accepted warp scheduling");
    dispatch.wsx = 0;

    array.state.magic2 = 0;
    check(!hat_metal_dispatch(kernel.get(), args.get()), "Accepted a corrupt buffer state footer");
    array.state.magic2 = BufferState::MAGIC;

    args.argv[1].variant = 'D';
    check(!hat_metal_dispatch(kernel.get(), args.get()), "Accepted an FP64 argument");
    args.argv[1] = buffer_arg(1, array, RW_BYTE);
    bool ok = hat_metal_dispatch(kernel.get(), args.get());
    check(ok, hat_metal_last_error());
    check(array.data[0] == 4, "A rejected dispatch broke the next dispatch");
}

void test_handle_lifetime() {
    auto gpu = device();
    auto kernel = compile(gpu.get(), "squares");
    gpu.reset();

    IntArray array(1);
    array.data[0] = -9;
    DispatchContext dispatch{};
    dispatch.dimensions = dispatch.gsx = dispatch.gsy = dispatch.gsz = 1;
    Arguments<2> args(dispatch);
    args.argv[1] = buffer_arg(1, array, RW_BYTE);

    bool ok = hat_metal_dispatch(kernel.get(), args.get());
    check(ok, hat_metal_last_error());
    check(array.data[0] == 81, "The kernel did not retain the device and queue");
    kernel.reset();
    hat_metal_release_kernel(nullptr);
    hat_metal_release_device(nullptr);
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "Expected one test name\n";
        return 2;
    }

    try {
        std::string_view name(argv[1]);
        if (name == "compile_errors") {
            test_compile_errors();
        } else if (name == "dispatch_1d") {
            test_one_dimensional_dispatch();
        } else if (name == "dispatch_2d") {
            test_two_dimensional_dispatch();
        } else if (name == "scalar_bindings") {
            test_scalar_bindings();
        } else if (name == "aliased_arguments") {
            test_aliased_arguments();
        } else if (name == "repeated_dispatch") {
            test_repeated_dispatch();
        } else if (name == "batch_dispatch") {
            test_batch_dispatch();
        } else if (name == "staging_reuse") {
            test_staging_reuse();
        } else if (name == "shared_buffers") {
            test_shared_buffers();
        } else if (name == "concurrent_dispatch") {
            test_concurrent_dispatch();
        } else if (name == "invalid_dispatch") {
            test_invalid_dispatch();
        } else if (name == "handle_lifetime") {
            test_handle_lifetime();
        } else {
            throw std::runtime_error("Unknown test name");
        }
    } catch (const std::exception &error) {
        std::cerr << argv[1] << ": " << error.what() << '\n';
        return 1;
    }
}
