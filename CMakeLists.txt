cmake_minimum_required(VERSION 3.15...4.4)
project(bachelor-thesis)

# GLOBAL SETTINGS
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)


list(APPEND CMAKE_PREFIX_PATH "/opt/libtorch")
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

find_package(dlib REQUIRED)

find_package(Armadillo REQUIRED)
find_package(cereal REQUIRED)
find_package(ensmallen REQUIRED)

# Prevent CMake from building tlx's internal tests and wasting compilation time
set(TLX_BUILD_TESTS OFF CACHE BOOL "Disable tlx tests" FORCE)

include(FetchContent)

# Declare and fetch the library
FetchContent_Declare(
    tlx
    GIT_REPOSITORY https://github.com/tlx/tlx.git
    GIT_TAG        v0.6.1 # Always pin a specific tag for academic reproducibility
)
FetchContent_MakeAvailable(tlx)

# matplot
include(FetchContent)

set(MATPLOTPP_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(MATPLOTPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    matplotplusplus
    GIT_REPOSITORY https://github.com/alandefreitas/matplotplusplus.git
    GIT_TAG v1.2.2
)
FetchContent_MakeAvailable(matplotplusplus)

# Google Test
enable_testing()
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG        v1.14.0 
)
FetchContent_MakeAvailable(googletest)

find_program(CLANG_TIDY_EXE NAMES clang-tidy)
if(CLANG_TIDY_EXE)
    #set(CMAKE_CXX_CLANG_TIDY "${CLANG_TIDY_EXE};-checks=bugprone-*,performance-*;-header-filter=.*") #readability-*
else()
    message(WARNING "clang-tidy not found! Please install it to enable static analysis.")
endif()

# SUBDIRECTORIES
add_subdirectory(src)
add_subdirectory(apps)
add_subdirectory(tests)