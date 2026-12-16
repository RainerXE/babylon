# Metal backend for HAT

The Metal backend translates reflected HAT Java kernels into Metal Shading
Language and runs them on Apple silicon. Eligible data buffers of up to 512 KiB,
including the HAT footer, are allocated in Metal shared storage when created
through a Metal accelerator. Java and the shader access the same allocation.
Dispatches wait for GPU writes before returning. If GPU execution fails after
writing a shared buffer, those writes can remain visible to Java.

Set `-Dhat.metal.zeroCopy=false` to allocate ordinary host buffers. Ordinary
host buffers, larger buffers, and allocations Metal declines use staging.
Each queue can reuse up to four staging buffers of up to 512 KiB each.
On macOS 12 and later, a dispatch using shared or cached buffers can wait for
a GPU completion signal. The runtime uses ordinary command-buffer completion
if the signal is unavailable or times out.

## Run the Java example

Use the Babylon JDK 28 built from this checkout. From the `hat` directory,
build the provider, example, and tests with Maven.

~~~sh
mvn -pl backends/ffi/metal,examples/matmul,tests,distribution -am package
java @.ffi-metal-example matmul.Main --size=1024 --iterations=3 --check
java @.ffi-metal-example matmul.Main --kernel=2DLIF16 --size=128 --iterations=3 --check
java @.ffi-metal-example matmul.Main --kernel=2DREGISTERTILING_FP16 --size=128 --iterations=3 --check
java @.ffi-metal-example matmul.Main --kernel=2DREGISTERTILING_V --size=128 --iterations=3 --check
java @.ffi-metal-example matmul.Main --kernel=2DSIMDGROUP_FP16 --size=1024 --iterations=3 --check
java @.ffi-metal-example matmul.Main --kernel=2DSIMDGROUP_BF16 --size=1024 --iterations=3 --check
java @.ffi-metal-test hat.test.TestMetal
java @.ffi-metal-test hat.test.TestBFloat16Type
java @.ffi-metal-test 'hat.test.TestMatMul#matrixMultiply2DRegisterTilingBFloat16'
java @.ffi-metal-test 'hat.test.TestMatMul#testMatrixMultiply2DTiling'
~~~

The matmul example also has a regression check for the vectorized kernel.
It checks signed inputs, repeated dispatches, and the output buffer boundary.

~~~sh
java @.ffi-metal-example \
  -cp 'examples/matmul/target/test-classes:build/hat-example-matmul-1.0.jar:build/hat-example-shared-1.0.jar:build/hat-core-1.0.jar:build/hat-optkl-1.0.jar:build/hat-backend-ffi-metal-1.0.jar' \
  matmul.MatMulChecks
~~~

The example defaults to tiled FP32 matrix multiplication. Its result checks
compare the first and last GPU iterations with the Java CPU implementation.
The compiler supports integer and FP32 kernels, FP16 and BF16 arithmetic and
conversions, and `Float2` and `Float4` vector operations and views. BF16 values
keep their raw 16-bit layout. With Metal Shading Language 3.1 or later, addition,
subtraction, and multiplication of two BF16 values use `bfloat` operators with
rounding after each operation. Mixed BF16/FP32 operations, division, and older
Metal language versions use FP32 arithmetic followed by BF16 rounding. Metal
on Apple M4 can flush subnormal arithmetic results to zero.
The compiler also supports scalar arguments, reflected helpers, workgroup-local
and thread-private memory, and workgroup barriers. The register-tiled matmul
variants require dimensions divisible by 64. FP64, atomics, and the HAT `Tile`
API are outside the current support scope.

## SIMD-group matrix multiply

The SIMD-group demo variants use HAT `Tensor` fragments with `shape(8, 8, 8)`,
FP16 or BF16 inputs, and FP32 accumulation and output. Metal lowers `loadF16`,
`loadBF16`, `mma`, and `store` to its cooperative matrix operations. Both
row-major and column-major addressing are supported. BF16 fragments require
Metal Shading Language 3.1 or later.

Use a 2D range with `Tile2D.of(8, 8)` and `Warp2D.of(true, false)`. The logical
grid dimensions must be positive multiples of eight, and the local X size must
be a multiple of 32. Each SIMD group computes one output tile. Kernel authors
must keep fragment operations uniform across the group and keep every loaded or
stored tile within its matrix. The demo accepts square matrices with sides
divisible by eight and checks all output elements against a Java FP32 reference.

Run the Java native-runtime and code generation checks after packaging.

~~~sh
java --enable-preview --enable-native-access=ALL-UNNAMED -Djava.library.path=build \
  -cp build/hat-backend-ffi-metal-1.0.jar:backends/ffi/metal/target/test-classes \
  hat.backend.ffi.MetalRuntimeChecks

java --enable-preview --add-modules=jdk.incubator.code \
  -cp 'build/*:backends/ffi/metal/target/test-classes' \
  hat.backend.ffi.MetalCodegenChecks

java @.ffi-metal-example \
  -cp 'build/hat-core-1.0.jar:build/hat-optkl-1.0.jar:build/hat-backend-ffi-metal-1.0.jar:backends/ffi/metal/target/test-classes' \
  hat.backend.ffi.MetalBufferChecks
~~~

## Build and test the native runtime

Run the native build and tests from the repository root on an Apple silicon Mac
with CMake and the Xcode Command Line Tools installed.

~~~sh
cmake -S hat/backends/ffi -B /tmp/hat-metal-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/hat-metal-build --target metal_backend_test metal_opengl_matmul
ctest --test-dir /tmp/hat-metal-build -R '^metal\.' --output-on-failure
~~~

The tests require a process with access to the GPU. Use verbose CTest output
to see the local Metal and OpenGL timings.

~~~sh
ctest --test-dir /tmp/hat-metal-build -R '^metal\.opengl_matmul$' -V
~~~

The comparison runs a naïve 128 × 128 FP32 matrix multiply through a Metal
compute kernel and an offscreen OpenGL 4.1 fragment shader. Both paths use
identical inputs and verify all results against a CPU implementation. The
medians cover input staging or upload, dispatch, synchronization, and host
readback. Both paths reuse their resources for this native fixture. The Java
matmul demo uses shared storage for eligible Metal allocations. Shader
compilation and initial setup are outside the measurements.

## Acknowledgments

Developed by RainerXE with help of Codex.
