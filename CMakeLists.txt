cmake_minimum_required(VERSION 3.19)
project(sparsax LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The compiler is whichever one CMake found on PATH.  On macOS its linker may still
# be older than the SDK: conda-forge's ld64 956.6 cannot read the stubs in SDK 27,
# which list the arm64e.x1 architecture, so it ignores libSystem and libc comes up
# undefined.  CMake's own compiler check misses this, because its test program calls
# nothing.  So link one that does, and if it fails, use an installed SDK that works.
# An SDK chosen through SDKROOT or CMAKE_OSX_SYSROOT is left alone.
if(APPLE)
    include(CheckCXXSourceCompiles)
    set(_link_probe "#include <cstdio>\nint main() { return std::puts(\"\") < 0; }")
    check_cxx_source_compiles("${_link_probe}" SPARSAX_SDK_LINKS)
    if(NOT SPARSAX_SDK_LINKS)
        set(_chosen_sdk "${CMAKE_OSX_SYSROOT}")
        set(_sdks "")
        if(NOT _chosen_sdk)
            execute_process(COMMAND xcrun --show-sdk-platform-path
                OUTPUT_VARIABLE _platform OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
            file(GLOB _sdks "${_platform}/Developer/SDKs/MacOSX*.sdk"
                "/Library/Developer/CommandLineTools/SDKs/MacOSX*.sdk")
            list(SORT _sdks COMPARE NATURAL ORDER DESCENDING)
        endif()
        foreach(_sdk IN LISTS _sdks)
            set(CMAKE_OSX_SYSROOT "${_sdk}")
            unset(SPARSAX_SDK_LINKS CACHE)
            check_cxx_source_compiles("${_link_probe}" SPARSAX_SDK_LINKS)
            if(SPARSAX_SDK_LINKS)
                # Cached, as SPARSAX_SDK_LINKS is: a rebuild skips this search.
                set(CMAKE_OSX_SYSROOT "${_sdk}" CACHE STRING "macOS SDK" FORCE)
                message(STATUS "sparsax: the linker cannot read the default SDK; using ${_sdk}")
                break()
            endif()
        endforeach()
        if(NOT SPARSAX_SDK_LINKS)
            string(REPLACE ";" ", " _tried "${_chosen_sdk}${_sdks}")
            message(FATAL_ERROR
                "${CMAKE_CXX_COMPILER} cannot link a C++ program against a macOS "
                "SDK (tried: ${_tried}). Its linker may be older than the SDK: "
                "install an older SDK with the Xcode Command Line Tools, or "
                "update the linker.")
        endif()
    endif()
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

# XLA FFI headers ship with jaxlib (header-only, nothing to link).
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import jax.ffi; print(jax.ffi.include_dir())"
    OUTPUT_VARIABLE XLA_FFI_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)

# --- CHOLMOD ---
# Prefer CMake's own package discovery first: modern SuiteSparse (>=6, as
# shipped by conda-forge, vcpkg, Homebrew, and a from-source `cmake --install`)
# exports a CHOLMODConfig.cmake with an imported target. This works
# regardless of where/how CHOLMOD was installed and needs no prefix-guessing.
# The exported target has been named both `SuiteSparse::CHOLMOD` and
# `CHOLMOD::CHOLMOD` across SuiteSparse/packaging versions, so check for both.
find_package(CHOLMOD CONFIG QUIET)

set(CHOLMOD_TARGET "")
if(TARGET SuiteSparse::CHOLMOD)
    set(CHOLMOD_TARGET SuiteSparse::CHOLMOD)
elseif(TARGET CHOLMOD::CHOLMOD)
    set(CHOLMOD_TARGET CHOLMOD::CHOLMOD)
endif()

if(NOT CHOLMOD_TARGET)
    # No CMake package found (e.g. an older distro package with no config
    # file). Fall back to guessing a prefix: default to the active Python
    # environment's prefix (conda-forge suitesparse), overridable with
    # -DCHOLMOD_PREFIX=... for non-Python-environment installs (system
    # packages, Homebrew, a custom install location).
    if(NOT DEFINED CHOLMOD_PREFIX)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -c "import sys; print(sys.prefix)"
            OUTPUT_VARIABLE CHOLMOD_PREFIX
            OUTPUT_STRIP_TRAILING_WHITESPACE)
    endif()

    # conda-forge installs headers/libs under <prefix>/Library on Windows,
    # directly under <prefix> on Linux/macOS.
    if(WIN32)
        set(CHOLMOD_HINT_PREFIX "${CHOLMOD_PREFIX}/Library")
    else()
        set(CHOLMOD_HINT_PREFIX "${CHOLMOD_PREFIX}")
    endif()

    # HINTS (not PATHS+NO_DEFAULT_PATH): try the guessed prefix first, but
    # still fall through to CMake's normal system search (e.g. Debian/Ubuntu's
    # multiarch /usr/lib/x86_64-linux-gnu/, Homebrew's /opt/homebrew) if that
    # guess is wrong or CHOLMOD lives somewhere standard instead.
    find_library(CHOLMOD_LIBRARY NAMES cholmod libcholmod
        HINTS ${CHOLMOD_HINT_PREFIX}/lib)
    find_path(CHOLMOD_INCLUDE_DIR cholmod.h
        HINTS ${CHOLMOD_HINT_PREFIX}/include/suitesparse ${CHOLMOD_HINT_PREFIX}/include)

    if(NOT CHOLMOD_LIBRARY OR NOT CHOLMOD_INCLUDE_DIR)
        message(FATAL_ERROR
            "CHOLMOD not found. Checked for a CMake package config, the "
            "prefix ${CHOLMOD_HINT_PREFIX}, and standard system locations. "
            "Install suitesparse (conda install -c conda-forge suitesparse; "
            "apt install libsuitesparse-dev; brew install suitesparse; vcpkg "
            "install suitesparse) or set CHOLMOD_PREFIX / CMAKE_PREFIX_PATH.")
    endif()
endif()

# --- KLU (SuiteSparse sparse LU for non-symmetric matrices) ---
# Same discovery strategy as CHOLMOD: prefer the CMake package config
# (SuiteSparse::KLU, shipped by conda-forge et al.), fall back to a prefix guess.
find_package(KLU CONFIG QUIET)

set(KLU_TARGET "")
if(TARGET SuiteSparse::KLU)
    set(KLU_TARGET SuiteSparse::KLU)
elseif(TARGET KLU::KLU)
    set(KLU_TARGET KLU::KLU)
endif()

if(NOT KLU_TARGET)
    if(NOT DEFINED KLU_HINT_PREFIX)
        if(DEFINED CHOLMOD_HINT_PREFIX)
            set(KLU_HINT_PREFIX "${CHOLMOD_HINT_PREFIX}")
        else()
            execute_process(
                COMMAND "${Python_EXECUTABLE}" -c "import sys; print(sys.prefix)"
                OUTPUT_VARIABLE KLU_PREFIX
                OUTPUT_STRIP_TRAILING_WHITESPACE)
            if(WIN32)
                set(KLU_HINT_PREFIX "${KLU_PREFIX}/Library")
            else()
                set(KLU_HINT_PREFIX "${KLU_PREFIX}")
            endif()
        endif()
    endif()
    find_library(KLU_LIBRARY NAMES klu libklu HINTS ${KLU_HINT_PREFIX}/lib)
    find_path(KLU_INCLUDE_DIR klu.h
        HINTS ${KLU_HINT_PREFIX}/include/suitesparse ${KLU_HINT_PREFIX}/include)
    if(NOT KLU_LIBRARY OR NOT KLU_INCLUDE_DIR)
        message(FATAL_ERROR
            "KLU not found. Checked for a CMake package config, the prefix "
            "${KLU_HINT_PREFIX}, and standard system locations. Install "
            "suitesparse (it ships KLU alongside CHOLMOD) or set "
            "CMAKE_PREFIX_PATH.")
    endif()
endif()

# --- UMFPACK (SuiteSparse multifrontal LU; the second LU backend, for the
# dense-graph regime where KLU's pivot-ordering reuse stops paying) ---
# Same discovery strategy as CHOLMOD and KLU.
find_package(UMFPACK CONFIG QUIET)

set(UMFPACK_TARGET "")
if(TARGET SuiteSparse::UMFPACK)
    set(UMFPACK_TARGET SuiteSparse::UMFPACK)
elseif(TARGET UMFPACK::UMFPACK)
    set(UMFPACK_TARGET UMFPACK::UMFPACK)
endif()

if(NOT UMFPACK_TARGET)
    if(NOT DEFINED UMFPACK_HINT_PREFIX)
        if(DEFINED CHOLMOD_HINT_PREFIX)
            set(UMFPACK_HINT_PREFIX "${CHOLMOD_HINT_PREFIX}")
        else()
            execute_process(
                COMMAND "${Python_EXECUTABLE}" -c "import sys; print(sys.prefix)"
                OUTPUT_VARIABLE UMFPACK_PREFIX
                OUTPUT_STRIP_TRAILING_WHITESPACE)
            if(WIN32)
                set(UMFPACK_HINT_PREFIX "${UMFPACK_PREFIX}/Library")
            else()
                set(UMFPACK_HINT_PREFIX "${UMFPACK_PREFIX}")
            endif()
        endif()
    endif()
    find_library(UMFPACK_LIBRARY NAMES umfpack libumfpack
        HINTS ${UMFPACK_HINT_PREFIX}/lib)
    find_path(UMFPACK_INCLUDE_DIR umfpack.h
        HINTS ${UMFPACK_HINT_PREFIX}/include/suitesparse ${UMFPACK_HINT_PREFIX}/include)
    if(NOT UMFPACK_LIBRARY OR NOT UMFPACK_INCLUDE_DIR)
        message(FATAL_ERROR
            "UMFPACK not found. Checked for a CMake package config, the prefix "
            "${UMFPACK_HINT_PREFIX}, and standard system locations. Install "
            "suitesparse (it ships UMFPACK alongside CHOLMOD and KLU) or set "
            "CMAKE_PREFIX_PATH.")
    endif()
endif()

# Locate nanobind via its Python package.
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE NANOBIND_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
list(APPEND CMAKE_PREFIX_PATH "${NANOBIND_CMAKE_DIR}")
find_package(nanobind REQUIRED CONFIG)

nanobind_add_module(sparsax_cpp NOMINSIZE
    src/cpp/module.cpp
    src/cpp/cholmod_core.cpp
    src/cpp/cholmod_handlers.cpp
    src/cpp/ghk.cpp
    src/cpp/klu.cpp
    src/cpp/shared_pattern.cpp
    src/cpp/umfpack.cpp)

target_include_directories(sparsax_cpp PRIVATE ${XLA_FFI_INCLUDE_DIR})

if(CHOLMOD_TARGET)
    target_link_libraries(sparsax_cpp PRIVATE ${CHOLMOD_TARGET})
else()
    target_include_directories(sparsax_cpp PRIVATE ${CHOLMOD_INCLUDE_DIR})
    target_link_libraries(sparsax_cpp PRIVATE ${CHOLMOD_LIBRARY})
endif()

if(KLU_TARGET)
    target_link_libraries(sparsax_cpp PRIVATE ${KLU_TARGET})
else()
    target_include_directories(sparsax_cpp PRIVATE ${KLU_INCLUDE_DIR})
    target_link_libraries(sparsax_cpp PRIVATE ${KLU_LIBRARY})
endif()

if(UMFPACK_TARGET)
    target_link_libraries(sparsax_cpp PRIVATE ${UMFPACK_TARGET})
else()
    target_include_directories(sparsax_cpp PRIVATE ${UMFPACK_INCLUDE_DIR})
    target_link_libraries(sparsax_cpp PRIVATE ${UMFPACK_LIBRARY})
endif()

# The supernodal selected inverse calls dtrsm, dsymm and dgemm directly, under the
# names and integer width in SuiteSparse_config.h, so it uses the same BLAS
# interface CHOLMOD does.  How those symbols resolve depends on the platform:
#  - ELF: at load, through libcholmod's own BLAS dependency.  Nothing extra to
#    link, and the library is exactly CHOLMOD's.
#  - macOS: a two-level namespace needs them at link time.  Accelerate exports
#    these LP64 Fortran names on every macOS, and the wheels' CHOLMOD uses it too.
#  - Windows: would need an import library, which is not wired up, so the selected
#    inverse keeps its simplicial form there: same answers, slower on large
#    factors.
if(APPLE)
    target_link_libraries(sparsax_cpp PRIVATE "-framework Accelerate")
    target_compile_definitions(sparsax_cpp PRIVATE SPARSAX_SUPERNODAL_SELINV)
elseif(UNIX)
    target_compile_definitions(sparsax_cpp PRIVATE SPARSAX_SUPERNODAL_SELINV)
endif()

# Embed an RPATH covering every library actually linked (CHOLMOD, and
# whatever BLAS/LAPACK/METIS it pulls in), wherever they really live --
# conda, Homebrew, apt, or vcpkg -- rather than hardcoding one guessed path.
set_target_properties(sparsax_cpp PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH_USE_LINK_PATH TRUE)

install(TARGETS sparsax_cpp LIBRARY DESTINATION .)