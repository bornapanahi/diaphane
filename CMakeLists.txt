# CMake turns this file into real build files (Visual Studio on Windows,
# Makefiles on Linux). You never edit those, only this.
cmake_minimum_required(VERSION 3.20)

project(diaphane VERSION 0.0.1 LANGUAGES CXX)

# Use C++17 and nothing newer, on every compiler.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build in Release mode unless told otherwise (fast code).
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The engine program. More .cpp files get added here as we write them.
add_executable(diaphane
  src/main.cpp
)

# Turn on lots of warnings. Warnings catch beginner mistakes early.
if(MSVC)
  target_compile_options(diaphane PRIVATE /W4 /permissive- /utf-8)
else()
  target_compile_options(diaphane PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Let `ctest` run a quick smoke test: the program must start and exit cleanly.
enable_testing()
add_test(NAME runs COMMAND diaphane --version)
