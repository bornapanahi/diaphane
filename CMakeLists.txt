# CMake turns this file into real build files (Visual Studio on Windows,
# Makefiles on Linux). You never edit those, only this.
cmake_minimum_required(VERSION 3.20)

project(diaphane VERSION 0.1.0 LANGUAGES CXX)

# Use C++17 and nothing newer, on every compiler.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build in Release mode unless told otherwise (fast code).
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Optional: let the compiler use every instruction THIS computer's CPU has
# (AVX2, AVX-512, ...). Faster, but the program may not run on an older
# CPU. Off by default. Turn on with: cmake -DDIAPHANE_NATIVE=ON ...
option(DIAPHANE_NATIVE "Optimize for this computer's CPU" OFF)
if(DIAPHANE_NATIVE)
  if(MSVC)
    add_compile_options(/arch:AVX2)
  else()
    add_compile_options(-march=native)
  endif()
endif()

# Turn on lots of warnings. Warnings catch beginner mistakes early.
function(diaphane_warnings target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endfunction()

# The engine itself, as a library, so the program and the tests share it.
add_library(diaphane_core STATIC
  src/ops.cpp
  src/quant.cpp
  src/model.cpp
  src/tokenizer.cpp
  src/transformer.cpp
  src/sampler.cpp
  src/glassbox.cpp
  src/threads.cpp
)
target_include_directories(diaphane_core PUBLIC src)
# std::thread needs the system's thread library on Linux. (The web build
# runs on one thread, so it skips this.)
if(NOT EMSCRIPTEN)
  find_package(Threads REQUIRED)
  target_link_libraries(diaphane_core PUBLIC Threads::Threads)
endif()
diaphane_warnings(diaphane_core)

# The command-line program.
add_executable(diaphane src/main.cpp)
target_link_libraries(diaphane PRIVATE diaphane_core)
diaphane_warnings(diaphane)

# The browser demo: the same engine compiled to WebAssembly with
# Emscripten (emcmake cmake ...). See web/README.md.
if(EMSCRIPTEN)
  # SIMD: the browser does 4 float (or 16 int8) operations at once.
  target_compile_options(diaphane_core PRIVATE -msimd128)
  add_executable(diaphane_web src/web_api.cpp)
  target_link_libraries(diaphane_web PRIVATE diaphane_core)
  diaphane_warnings(diaphane_web)
  target_link_options(diaphane_web PRIVATE
    -sMODULARIZE=1 -sEXPORT_NAME=createDiaphane -sENVIRONMENT=worker
    -sALLOW_MEMORY_GROWTH=1 -sFORCE_FILESYSTEM=1
    "-sEXPORTED_FUNCTIONS=['_dp_load','_dp_info','_dp_start','_dp_next']"
    "-sEXPORTED_RUNTIME_METHODS=['ccall','FS']")
  return()  # no command-line program or tests on the web
endif()

# Tests: run them with `ctest`.
enable_testing()
add_executable(test_core tests/test_core.cpp)
target_link_libraries(test_core PRIVATE diaphane_core)
diaphane_warnings(test_core)
add_test(NAME core COMMAND test_core)
add_test(NAME runs COMMAND diaphane --version)
