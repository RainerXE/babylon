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

#define GL_SILENCE_DEPRECATION
#include <OpenGL/OpenGL.h>
#include <OpenGL/gl3.h>

#include "metal_backend.h"
#include "shared.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

constexpr int Side = 128;
constexpr int Elements = Side * Side;
constexpr int Warmups = 5;
constexpr int Samples = 21;
using Matrix = std::array<float, Elements>;

constexpr char MetalSource[] = R"(
#include <metal_stdlib>
using namespace metal;

struct Matrix {
    int length;
    float data[16384];
};

kernel void multiply(const device Matrix &a [[buffer(0)]],
                     const device Matrix &b [[buffer(1)]],
                     device Matrix &result [[buffer(2)]],
                     uint2 position [[thread_position_in_grid]],
                     uint2 size [[threads_per_grid]]) {
    float sum = 0;
    for (uint k = 0; k < size.x; k++) {
        sum += a.data[position.y * size.x + k] * b.data[k * size.x + position.x];
    }
    result.data[position.y * size.x + position.x] = sum;
}
)";

constexpr char VertexSource[] = R"(
#version 410 core
void main() {
    vec2 position = vec2(gl_VertexID == 1 ? 3.0 : -1.0,
                         gl_VertexID == 2 ? 3.0 : -1.0);
    gl_Position = vec4(position, 0.0, 1.0);
}
)";

constexpr char FragmentSource[] = R"(
#version 410 core
uniform sampler2D a;
uniform sampler2D b;
uniform int size;
out float result;
void main() {
    ivec2 position = ivec2(gl_FragCoord.xy);
    float sum = 0.0;
    for (int k = 0; k < size; k++) {
        sum += texelFetch(a, ivec2(k, position.y), 0).r *
               texelFetch(b, ivec2(position.x, k), 0).r;
    }
    result = sum;
}
)";

struct HatMatrix {
    int length = Elements;
    Matrix data{};
    BufferState state{};

    HatMatrix() {
        state.magic1 = state.magic2 = BufferState::MAGIC;
        state.ptr = this;
        state.length = sizeof(length) + sizeof(data);
        state.state = BufferState::NEW_STATE;
    }
};

struct Arguments {
    unsigned argc = 4;
    unsigned char padding[12]{};
    KernelArg argv[4]{};
};

static_assert(offsetof(Arguments, argv) == offsetof(ArgArray_s, argv));

class OpenGLContext {
    CGLContextObj context_ = nullptr;

public:
    OpenGLContext() {
        const CGLPixelFormatAttribute attributes[] = {
            kCGLPFAOpenGLProfile, CGLPixelFormatAttribute(kCGLOGLPVersion_GL4_Core),
            kCGLPFAAccelerated, CGLPixelFormatAttribute(0)
        };
        CGLPixelFormatObj format = nullptr;
        GLint count = 0;
        CGLError error = CGLChoosePixelFormat(attributes, &format, &count);
        if (error != kCGLNoError || format == nullptr) {
            throw std::runtime_error("Could not choose an accelerated OpenGL 4.1 core pixel format");
        }

        error = CGLCreateContext(format, nullptr, &context_);
        CGLReleasePixelFormat(format);
        if (error != kCGLNoError || context_ == nullptr) {
            throw std::runtime_error("Could not create an offscreen OpenGL context");
        }
        if (CGLSetCurrentContext(context_) != kCGLNoError) {
            CGLReleaseContext(context_);
            throw std::runtime_error("Could not make the OpenGL context current");
        }
    }

    ~OpenGLContext() {
        CGLSetCurrentContext(nullptr);
        CGLReleaseContext(context_);
    }

    OpenGLContext(const OpenGLContext &) = delete;
    OpenGLContext &operator=(const OpenGLContext &) = delete;
};

GLuint compile_shader(GLenum type, const char *source) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    GLint compiled;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (!compiled) {
        char log[1024]{};
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        throw std::runtime_error(std::string("OpenGL shader compilation: ") + log);
    }
    return shader;
}

GLuint make_program() {
    GLuint vertex = compile_shader(GL_VERTEX_SHADER, VertexSource);
    GLuint fragment = compile_shader(GL_FRAGMENT_SHADER, FragmentSource);
    GLuint program = glCreateProgram();
    glAttachShader(program, vertex);
    glAttachShader(program, fragment);
    glLinkProgram(program);
    glDeleteShader(vertex);
    glDeleteShader(fragment);

    GLint linked;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[1024]{};
        glGetProgramInfoLog(program, sizeof(log), nullptr, log);
        throw std::runtime_error(std::string("OpenGL program linking: ") + log);
    }
    return program;
}

template <typename Dispatch>
double median_milliseconds(Dispatch dispatch) {
    for (int i = 0; i < Warmups; i++) {
        dispatch();
    }

    std::array<double, Samples> milliseconds{};
    for (double &elapsed : milliseconds) {
        auto start = std::chrono::steady_clock::now();
        dispatch();
        elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    }
    std::sort(milliseconds.begin(), milliseconds.end());
    return milliseconds[Samples / 2];
}

double run_metal(HatMatrix &a, HatMatrix &b, HatMatrix &result) {
    std::unique_ptr<MetalDevice, decltype(&hat_metal_release_device)> device(
        hat_metal_create_device(), hat_metal_release_device);
    if (!device) {
        throw std::runtime_error(hat_metal_last_error());
    }
    std::unique_ptr<MetalKernel, decltype(&hat_metal_release_kernel)> kernel(
        hat_metal_compile(device.get(), MetalSource, "multiply"), hat_metal_release_kernel);
    if (!kernel) {
        throw std::runtime_error(hat_metal_last_error());
    }

    DispatchContext dispatch{};
    dispatch.dimensions = 2;
    dispatch.gsx = dispatch.gsy = Side;
    dispatch.gsz = 1;
    dispatch.lsx = dispatch.lsy = 8;
    dispatch.lsz = 1;
    Arguments args;
    args.argv[0].variant = '&';
    args.argv[0].value.buffer = {&dispatch, sizeof(dispatch), RO_BYTE};
    args.argv[1].value.buffer = {&a, sizeof(a), RO_BYTE};
    args.argv[2].value.buffer = {&b, sizeof(b), RO_BYTE};
    args.argv[3].value.buffer = {&result, sizeof(result), WO_BYTE};
    for (unsigned index = 1; index < args.argc; index++) {
        args.argv[index].idx = index;
        args.argv[index].variant = '&';
    }

    return median_milliseconds([&] {
        if (!hat_metal_dispatch(kernel.get(), reinterpret_cast<const ArgArray_s *>(&args))) {
            throw std::runtime_error(hat_metal_last_error());
        }
    });
}

double run_opengl(const Matrix &a, const Matrix &b, Matrix &result) {
    OpenGLContext context;
    std::cout << "OpenGL: " << glGetString(GL_VERSION) << " / " << glGetString(GL_RENDERER) << '\n';

    GLuint textures[3];
    glGenTextures(3, textures);
    for (unsigned i = 0; i < 3; i++) {
        glActiveTexture(GL_TEXTURE0 + i);
        glBindTexture(GL_TEXTURE_2D, textures[i]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, Side, Side, 0, GL_RED, GL_FLOAT, nullptr);
    }

    GLuint framebuffer;
    glGenFramebuffers(1, &framebuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[2], 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        throw std::runtime_error("OpenGL framebuffer is incomplete");
    }

    GLuint vertex_array;
    glGenVertexArrays(1, &vertex_array);
    glBindVertexArray(vertex_array);
    glViewport(0, 0, Side, Side);

    GLuint program = make_program();
    glUseProgram(program);
    glUniform1i(glGetUniformLocation(program, "a"), 0);
    glUniform1i(glGetUniformLocation(program, "b"), 1);
    glUniform1i(glGetUniformLocation(program, "size"), Side);

    return median_milliseconds([&] {
        glActiveTexture(GL_TEXTURE0);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, Side, Side, GL_RED, GL_FLOAT, a.data());
        glActiveTexture(GL_TEXTURE1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, Side, Side, GL_RED, GL_FLOAT, b.data());
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glReadPixels(0, 0, Side, Side, GL_RED, GL_FLOAT, result.data());
        GLenum error = glGetError();
        if (error != GL_NO_ERROR) {
            throw std::runtime_error("OpenGL matrix dispatch failed with error " +
                                     std::to_string(error));
        }
    });
}

} // namespace

int main() {
    try {
        HatMatrix a;
        HatMatrix b;
        HatMatrix metal;
        Matrix opengl;
        for (int i = 0; i < Elements; i++) {
            a.data[i] = float(i % 11 - 5);
            b.data[i] = float(i % 7 - 3);
        }

        double metal_ms = run_metal(a, b, metal);
        double opengl_ms = run_opengl(a.data, b.data, opengl);
        for (int i = 0; i < Side; i++) {
            for (int j = 0; j < Side; j++) {
                int expected = 0;
                for (int k = 0; k < Side; k++) {
                    expected += int(a.data[i * Side + k]) * int(b.data[k * Side + j]);
                }
                int index = i * Side + j;
                if (metal.data[index] != expected || opengl[index] != expected) {
                    throw std::runtime_error("CPU comparison failed at row " + std::to_string(i) +
                                             ", column " + std::to_string(j));
                }
            }
        }

        std::cout << "Verified " << Elements << " FP32 MatMul outputs against the CPU.\n"
                  << std::fixed << std::setprecision(3)
                  << "Median host-to-host time over " << Samples << " runs with "
                  << Warmups << " warmups\n"
                  << "Metal compute: " << metal_ms << " ms\n"
                  << "OpenGL fragment: " << opengl_ms << " ms\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
