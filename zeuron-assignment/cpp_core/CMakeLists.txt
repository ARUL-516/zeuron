cmake_minimum_required(VERSION 3.16)
project(biomech_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(biomech_core
    src/biomech_core.cpp
)
target_include_directories(biomech_core PUBLIC include)
target_compile_options(biomech_core PRIVATE -Wall -Wextra -Wpedantic)

enable_testing()
add_executable(test_biomech_core tests/test_biomech_core.cpp)
target_link_libraries(test_biomech_core PRIVATE biomech_core)
add_test(NAME biomech_core_smoke COMMAND test_biomech_core)
