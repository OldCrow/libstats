# cmake/CodeLayout.cmake — make libstats' kernel costs independent of where the linker puts them.
#
# Why: on Skylake-family Intel cores (Skylake through Coffee Lake, Kaby Lake included), the
# microcode fix for the JCC erratum keeps the decoded-uop cache from holding a jump that crosses or
# ends on a 32-byte boundary. Whether a kernel's hot loop has such a jump depends on where the
# linker places libstats' code, and that differs in every program that links it. On K (Kaby Lake,
# 2026-12-17), Cauchy PDF took 6.2 or 8.1 cycles per element depending only on a 16-byte shift of
# the library in the link, so a measured row cost described one placement, not the library
# (docs/bench-evidence/2026-12-17-kabylake-avx-sse-state/).
#
# What: on x86-64, two options for libstats' own object libraries:
#   - pad branches so that no jump crosses or ends on a 32-byte boundary
#     (clang -mbranches-within-32B-boundaries; GCC through the assembler; MSVC /QIntel-jcc-erratum);
#   - align every loop to 64 bytes (-falign-loops=64; MSVC has no equivalent), which also gives each
#     object's text section 64-byte alignment, so a loop's position within a line no longer moves.
# Neither alone was enough; together they held Cauchy PDF within 0.4% at four link offsets.
#
# Scope: libstats' own targets only. corvus's CDF paths moved at most 0.6% across the same offsets
# without the options, and an installed corvus would not get them anyway; its cheap span kernels are
# untested (OldCrow/corvus#127). Highway is prebuilt and out of reach. Code that a consumer compiles
# from libstats headers is not covered.
#
# LIBSTATS_STABLE_CODE_LAYOUT=OFF is for experiments only: every row cost and dispatch threshold in
# this project assumes the options.

option(
    LIBSTATS_STABLE_CODE_LAYOUT
    "x86-64: pad branches off 32-byte boundaries and align loops to 64 bytes (JCC erratum)"
    ON
)

include(CheckCXXCompilerFlag)

# Does the option change the code? A compiler may accept one and ignore it: clang 23 and AppleClang
# 21 do so with -mbranches-within-32B-boundaries for macOS
# (docs/bench-evidence/2026-12-29-K-step44/student-t-trace.md). Compiles CodeLayoutProbe.cpp twice
# without the option and once with it, and compares the objects. Sets <out> to FALSE only if all
# three are the same; where a compile fails or two equal ones differ, nothing is shown: TRUE.
# The compiler runs directly because try_compile hands back an archive, whose time stamps differ.
function(_libstats_layout_option_works flag out)
    if(DEFINED ${out})
        return()
    endif()
    set(_dir "${CMAKE_BINARY_DIR}/CMakeFiles/CodeLayoutProbe")
    file(MAKE_DIRECTORY "${_dir}")
    set(_command "${CMAKE_CXX_COMPILER}" ${CMAKE_CXX_COMPILER_ARG1})
    if(CMAKE_CXX_COMPILER_TARGET AND CMAKE_CXX_COMPILE_OPTIONS_TARGET)
        list(APPEND _command "${CMAKE_CXX_COMPILE_OPTIONS_TARGET}${CMAKE_CXX_COMPILER_TARGET}")
    endif()
    if(APPLE AND CMAKE_OSX_ARCHITECTURES)
        list(APPEND _command -arch "${CMAKE_OSX_ARCHITECTURES}")
    endif()
    # One object name for all three: some compilers write it into the object.
    if(MSVC)
        list(
            APPEND _command
            /nologo
            /O2
            /Brepro
            /c
            /Foprobe.obj
        )
        set(_object "${_dir}/probe.obj")
    else()
        list(APPEND _command -O2 -c -o probe.o)
        set(_object "${_dir}/probe.o")
    endif()
    set(_hashes "")
    foreach(_option IN ITEMS "" "" "${flag}")
        file(REMOVE "${_object}")
        execute_process(
            COMMAND ${_command} ${_option} "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/CodeLayoutProbe.cpp"
            WORKING_DIRECTORY "${_dir}"
            RESULT_VARIABLE _result
            OUTPUT_QUIET
            ERROR_QUIET
        )
        if(NOT _result EQUAL 0 OR NOT EXISTS "${_object}")
            message(STATUS "Code layout: the effect of ${flag} could not be checked")
            set(${out} TRUE CACHE INTERNAL "${flag} changes the code, or could not be checked")
            return()
        endif()
        file(SHA256 "${_object}" _hash)
        list(APPEND _hashes "${_hash}")
    endforeach()
    list(REMOVE_DUPLICATES _hashes)
    list(LENGTH _hashes _distinct)
    if(_distinct EQUAL 1)
        set(_works FALSE)
    else()
        set(_works TRUE)
    endif()
    set(${out} ${_works} CACHE INTERNAL "${flag} changes the code, or could not be checked")
endfunction()

# Decide the options once, at include time.
set(LIBSTATS_CODE_LAYOUT_FLAGS "")
if(LIBSTATS_STABLE_CODE_LAYOUT)
    string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _libstats_proc)
    if(APPLE AND CMAKE_OSX_ARCHITECTURES)
        # A multi-architecture build ("x86_64;arm64") matches nothing below and gets no options.
        string(TOLOWER "${CMAKE_OSX_ARCHITECTURES}" _libstats_proc)
    endif()
    if(_libstats_proc MATCHES "^(x86_64|amd64|x64)$")
        if(MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            set(_libstats_wanted "/QIntel-jcc-erratum")
        elseif(MSVC)
            set(_libstats_wanted
                "/clang:-mbranches-within-32B-boundaries"
                "/clang:-falign-loops=64"
            )
        elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            set(_libstats_wanted "-Wa,-mbranches-within-32B-boundaries" "-falign-loops=64")
        else()
            set(_libstats_wanted "-mbranches-within-32B-boundaries" "-falign-loops=64")
        endif()
        foreach(_flag IN LISTS _libstats_wanted)
            string(MAKE_C_IDENTIFIER "LIBSTATS_CXX_ACCEPTS${_flag}" _var)
            check_cxx_compiler_flag("${_flag}" ${_var})
            if(${_var})
                list(APPEND LIBSTATS_CODE_LAYOUT_FLAGS "${_flag}")
                _libstats_layout_option_works("${_flag}" ${_var}_WORKS)
                if(NOT ${_var}_WORKS)
                    message(
                        WARNING
                        "Code layout: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} accepts "
                        "${_flag} and ignores it; on Skylake-family CPUs kernel costs will depend on "
                        "link placement, so take no timing record from this build there"
                    )
                endif()
            else()
                message(
                    WARNING
                    "Code layout: ${CMAKE_CXX_COMPILER_ID} rejects ${_flag}; on "
                    "Skylake-family CPUs kernel costs will depend on link placement"
                )
            endif()
        endforeach()
        message(STATUS "Code layout: ${LIBSTATS_CODE_LAYOUT_FLAGS}")
    else()
        message(STATUS "Code layout: not a single x86-64 target (${_libstats_proc}); none applied")
    endif()
else()
    message(STATUS "Code layout: LIBSTATS_STABLE_CODE_LAYOUT=OFF (experiments only)")
endif()

# Apply the options PRIVATE to one of libstats' own compiled targets.
function(libstats_apply_code_layout target)
    if(LIBSTATS_CODE_LAYOUT_FLAGS)
        target_compile_options(${target} PRIVATE ${LIBSTATS_CODE_LAYOUT_FLAGS})
    endif()
endfunction()
