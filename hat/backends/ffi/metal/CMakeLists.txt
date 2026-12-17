cmake_minimum_required(VERSION 3.22.1)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(metal_backend LANGUAGES CXX OBJCXX)
    set(CMAKE_CXX_STANDARD 17)
    include(CTest)
else()
    enable_language(OBJCXX)
endif()

find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(METAL_FRAMEWORK Metal REQUIRED)

add_library(metal_backend SHARED src/main/native/objc/metal_backend.mm)
set_target_properties(metal_backend PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED YES)
target_include_directories(metal_backend PUBLIC src/main/native/include)
target_include_directories(metal_backend SYSTEM PRIVATE ../shared/src/main/native/include)
target_compile_options(metal_backend PRIVATE -fobjc-arc -Wall -Wextra)
target_link_libraries(metal_backend PRIVATE ${FOUNDATION_FRAMEWORK} ${METAL_FRAMEWORK})

if(BUILD_TESTING)
    add_executable(metal_backend_test src/test/native/metal_backend_test.cpp)
    target_include_directories(metal_backend_test SYSTEM PRIVATE ../shared/src/main/native/include)
    target_compile_options(metal_backend_test PRIVATE -Wall -Wextra)
    target_link_libraries(metal_backend_test PRIVATE metal_backend)

    foreach(test_name IN ITEMS compile_errors dispatch_1d dispatch_2d scalar_bindings aliased_arguments
                               repeated_dispatch batch_dispatch staging_reuse shared_buffers concurrent_dispatch
                               invalid_dispatch handle_lifetime)
        add_test(NAME metal.${test_name} COMMAND metal_backend_test ${test_name})
    endforeach()

    find_library(OPENGL_FRAMEWORK OpenGL)
    if(OPENGL_FRAMEWORK)
        add_executable(metal_opengl_matmul src/test/native/metal_opengl_matmul.cpp)
        target_include_directories(metal_opengl_matmul SYSTEM PRIVATE ../shared/src/main/native/include)
        target_compile_options(metal_opengl_matmul PRIVATE -Wall -Wextra)
        target_link_libraries(metal_opengl_matmul PRIVATE metal_backend ${OPENGL_FRAMEWORK})
        add_test(NAME metal.opengl_matmul COMMAND metal_opengl_matmul)
    endif()
endif()
