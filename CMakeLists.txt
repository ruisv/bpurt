cmake_minimum_required(VERSION 3.22)
project(bpurt LANGUAGES CXX VERSION 0.3.1)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# ── libbpu: the board's user-space BPU driver library, the only vendor code bpurt uses ──
set(BPURT_BPU_ROOT "/usr/hobot" CACHE PATH "directory holding include/hb_bpu.h and lib/libbpu.so")
find_path(BPURT_BPU_INCLUDE hb_bpu.h HINTS "${BPURT_BPU_ROOT}/include")
find_library(BPURT_BPU_LIB NAMES bpu HINTS "${BPURT_BPU_ROOT}/lib")
find_package(Threads REQUIRED)

# ── version.h: BPURT_VERSION and its parts, for programs that check what they build against ──
configure_file(cmake/version.h.in "${CMAKE_CURRENT_BINARY_DIR}/include/bpurt/version.h" @ONLY)

# ── bpurt::status — BPU memory and load, read from /proc and sysfs (no libbpu) ──
add_library(bpurt_status STATIC src/status.cc)
set_target_properties(bpurt_status PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(bpurt_status PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

# ── bputop ──
option(BPURT_BUILD_BPUTOP "Build bputop, the BPU monitor" ON)
if(BPURT_BUILD_BPUTOP AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(bputop tools/bputop.cc)
  target_link_libraries(bputop PRIVATE bpurt_status)
  target_compile_definitions(bputop PRIVATE BPUTOP_VERSION="${PROJECT_VERSION}")
  install(TARGETS bputop RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(NOT (BPURT_BPU_INCLUDE AND BPURT_BPU_LIB))
  message(WARNING "bpurt: libbpu not found (set -DBPURT_BPU_ROOT) — only bputop is built. "
                  "This is expected off the board.")
  return()
endif()

# The kernel packs of bpurt::ops that are present (ops/gemm_<march>.hbm + .json).
file(GLOB BPURT_OPS_FILES "${CMAKE_CURRENT_SOURCE_DIR}/ops/gemm_*.hbm" "${CMAKE_CURRENT_SOURCE_DIR}/ops/gemm_*.json")

# ── bpurt — the runtime ──
# A shared library on purpose: a process must hold one copy of it. The copy owns the BPU core
# handle, the record of every BPU allocation (released at exit) and the turn-taking between
# multi-core graphs; two static copies in one process (say, two libraries that each linked
# one) would each think they are alone.
add_library(bpurt SHARED
  src/hbm_file.cc src/descriptor.cc src/bpu.cc src/model.cc src/graph.cc src/image.cc
  src/cpu_kernels.cc src/cpu_nn.cc src/cpu_sort.cc src/cpu_nodes.cc src/stream.cc src/trace.cc src/status.cc
  src/ops_gemm.cc src/ops_cpu.cc)
add_library(bpurt::bpurt ALIAS bpurt)
set_target_properties(bpurt PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR})
target_include_directories(bpurt PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_include_directories(bpurt PRIVATE src)
target_include_directories(bpurt SYSTEM PRIVATE "${BPURT_BPU_INCLUDE}")
target_sources(bpurt PRIVATE src/spu.cc)   # nodes that call code on the SPU
target_link_libraries(bpurt PRIVATE "${BPURT_BPU_LIB}" ${CMAKE_DL_LIBS} PUBLIC Threads::Threads)
# The vendor's CPU kernels round every multiply and add on its own; a fused multiply-add
# would round once and change the last bit (src/cpu_kernels.h).
set_source_files_properties(src/cpu_kernels.cc src/cpu_sort.cc PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
# cpu_nn.cc also uses the f16 conversions and the int8 dot product of the boards' Cortex-A78AE.
set_source_files_properties(src/cpu_nn.cc PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-march=armv8.2-a+fp16+dotprod")
# The int8 GEMM of bpurt::ops on the CPU is built on the same int8 dot product.
set_source_files_properties(src/ops_cpu.cc PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  target_compile_options(bpurt PRIVATE -O3 -march=armv8.2-a)
endif()

# ── bpurt-run: describe a model, or time it (tools/bpurt_run.cc) ──
add_executable(bpurt_run tools/bpurt_run.cc)
set_target_properties(bpurt_run PROPERTIES OUTPUT_NAME bpurt-run
  # installed: <prefix>/bin/bpurt-run finds <prefix>/lib/libbpurt.so (a conda env is not on
  # the loader's path)
  INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
target_link_libraries(bpurt_run PRIVATE bpurt)
install(TARGETS bpurt_run RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# ── tests that need the board (tests/) ──
option(BPURT_BUILD_TESTS "Build the board tests" ON)
if(BPURT_BUILD_TESTS)
  # the descriptor builder, without running anything (tests/desc_dump.cc)
  add_executable(bpurt_desc_dump tests/desc_dump.cc)
  target_include_directories(bpurt_desc_dump PRIVATE src)
  target_link_libraries(bpurt_desc_dump PRIVATE bpurt)

  # streams and events against plain runs (tests/stream_test.cc)
  add_executable(bpurt_stream_test tests/stream_test.cc)
  target_link_libraries(bpurt_stream_test PRIVATE bpurt)
  # graphs whose runs pick their core, from several threads at once (tests/anycore_test.cc)
  add_executable(bpurt_anycore_test tests/anycore_test.cc)
  target_link_libraries(bpurt_anycore_test PRIVATE bpurt Threads::Threads)
  # two multi-core graphs from two threads, at one priority and at two (tests/turn_test.cc)
  add_executable(bpurt_turn_test tests/turn_test.cc)
  target_link_libraries(bpurt_turn_test PRIVATE bpurt Threads::Threads)
  # bpurt::ops: the int8 GEMM on both devices against a plain reference, and its timing
  # (tests/ops_test.cc)
  add_executable(bpurt_ops_test tests/ops_test.cc)
  target_link_libraries(bpurt_ops_test PRIVATE bpurt Threads::Threads)
  # a graph taken back into use after a run failed on the BPU (tests/reset_test.cc)
  add_executable(bpurt_reset_test tests/reset_test.cc)
  target_link_libraries(bpurt_reset_test PRIVATE bpurt)
  # cv::Mat in BPU memory (tests/opencv_test.cc), where OpenCV is found (e.g. a conda env)
  if(DEFINED ENV{CONDA_PREFIX})
    list(APPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
  endif()
  find_package(OpenCV CONFIG QUIET COMPONENTS core imgproc)
  if(OpenCV_FOUND)
    add_executable(bpurt_opencv_test tests/opencv_test.cc)
    target_link_libraries(bpurt_opencv_test PRIVATE bpurt opencv_core opencv_imgproc)
    # An OpenCV built with a newer compiler than the board's needs the libstdc++ beside it: put
    # that directory on the run path, as DT_RPATH so that OpenCV's own dependencies use it too.
    get_filename_component(BPURT_OPENCV_LIB "${OpenCV_DIR}/../.." ABSOLUTE)
    target_link_directories(bpurt_opencv_test PRIVATE "${BPURT_OPENCV_LIB}")
    # This build's libbpurt first: that directory may hold an installed one too.
    target_link_options(bpurt_opencv_test PRIVATE "-Wl,--disable-new-dtags" "-Wl,-rpath,$<TARGET_FILE_DIR:bpurt>"
                        "-Wl,-rpath,${BPURT_OPENCV_LIB}")
  endif()

  # against the vendor runtime: bit-exactness, timing, soak, priority (tests/compare.cc)
  find_package(Hobot QUIET)
  if(Hobot_FOUND)
    add_executable(bpurt_compare tests/compare.cc)
    target_include_directories(bpurt_compare PRIVATE src)   # the module's test hooks
    target_include_directories(bpurt_compare SYSTEM PRIVATE "${BPURT_BPU_INCLUDE}")
    target_link_libraries(bpurt_compare PRIVATE bpurt hobot::dnn)
  endif()

  # the CPU kernels against the vendor's own, called directly (tests/kernels_vs_stock.cc).
  # Needs the runtime's kernel headers (ude/, hbtl/), which the board image does not carry.
  set(BPURT_HBTL_INCLUDE_DIR "" CACHE PATH "directory holding the hobot kernel headers ude/ and hbtl/")
  if(Hobot_FOUND AND BPURT_HBTL_INCLUDE_DIR)
    find_path(BPURT_HBTL_INCLUDE hbtl/internal/Dispatch/Dispatcher.h
      HINTS "${BPURT_HBTL_INCLUDE_DIR}" NO_DEFAULT_PATH)
    find_library(BPURT_HBTL_LIB NAMES hbtl HINTS "${HOBOT_LIB_DIR}" PATHS "${HOBOT_SYSTEM_LIB_DIR}")
    if(BPURT_HBTL_INCLUDE AND BPURT_HBTL_LIB)
      add_executable(bpurt_kernels_vs_stock tests/kernels_vs_stock.cc)
      target_include_directories(bpurt_kernels_vs_stock PRIVATE src)
      target_include_directories(bpurt_kernels_vs_stock SYSTEM PRIVATE "${BPURT_HBTL_INCLUDE}")
      target_link_libraries(bpurt_kernels_vs_stock PRIVATE bpurt hobot::dnn "${BPURT_HBTL_LIB}")
      target_link_options(bpurt_kernels_vs_stock PRIVATE -Wl,--allow-shlib-undefined)
    endif()
  endif()
endif()

# ── Python: the `bpurt` package (python/) ──
option(BPURT_BUILD_PYTHON "Build the Python package (needs nanobind)" ON)
if(BPURT_BUILD_PYTHON)
  find_package(Python 3.8 COMPONENTS Interpreter Development.Module)
  if(Python_FOUND)
    execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT RESULT_VARIABLE _nb_rc ERROR_QUIET)
  endif()
  if(Python_FOUND AND _nb_rc EQUAL 0)
    find_package(nanobind CONFIG REQUIRED)
    nanobind_add_module(_bpurt python/bpurt_py.cc)
    target_link_libraries(_bpurt PRIVATE bpurt)
    # Installed as <site-packages>/bpurt/_bpurt.so; libbpurt.so is in <prefix>/lib.
    set_target_properties(_bpurt PROPERTIES INSTALL_RPATH "$ORIGIN/../../..")
    # A runnable package in the build tree: build/python/bpurt (PYTHONPATH=build/python). The
    # module is copied when it is relinked, the Python file whenever it changes.
    add_custom_command(TARGET _bpurt POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/python/bpurt"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:_bpurt> "${CMAKE_CURRENT_BINARY_DIR}/python/bpurt/")
    set(BPURT_PY_FILES __init__.py ops.py)
    set(_bpurt_py_out "")
    foreach(f ${BPURT_PY_FILES})
      add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/python/bpurt/${f}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/python/bpurt"
        COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/python/bpurt/${f}"
                "${CMAKE_CURRENT_BINARY_DIR}/python/bpurt/${f}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/python/bpurt/${f}")
      list(APPEND _bpurt_py_out "${CMAKE_CURRENT_BINARY_DIR}/python/bpurt/${f}")
    endforeach()
    add_custom_target(bpurt_python_package ALL DEPENDS ${_bpurt_py_out})
    set(BPURT_SITE_DIR "${CMAKE_INSTALL_LIBDIR}/python${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}/site-packages")
    install(TARGETS _bpurt LIBRARY DESTINATION "${BPURT_SITE_DIR}/bpurt")
    install(FILES python/bpurt/__init__.py python/bpurt/ops.py DESTINATION "${BPURT_SITE_DIR}/bpurt")
  else()
    message(STATUS "bpurt: Python package skipped (no Python with nanobind)")
  endif()
endif()

# ── install: headers, library, CMake package (find_package(bpurt)), pkg-config ──
set(BPURT_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/bpurt)
install(DIRECTORY include/bpurt DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
# The BPU kernel packs of bpurt::ops (ops/, built by tools/ops/gen_gemm.py on the convert host):
# <prefix>/share/bpurt/ops, where the library looks for them.
install(FILES ${BPURT_OPS_FILES} DESTINATION ${CMAKE_INSTALL_DATADIR}/bpurt/ops)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/include/bpurt/version.h" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/bpurt)
install(TARGETS bpurt EXPORT bpurtTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(EXPORT bpurtTargets NAMESPACE bpurt:: DESTINATION ${BPURT_CMAKE_DIR})
configure_package_config_file(cmake/bpurtConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/bpurtConfig.cmake" INSTALL_DESTINATION ${BPURT_CMAKE_DIR})
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/bpurtConfigVersion.cmake"
  COMPATIBILITY SameMinorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/bpurtConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/bpurtConfigVersion.cmake"
        DESTINATION ${BPURT_CMAKE_DIR})
configure_file(cmake/bpurt.pc.in "${CMAKE_CURRENT_BINARY_DIR}/bpurt.pc" @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/bpurt.pc" DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

message(STATUS "bpurt ${PROJECT_VERSION}: libbpu ${BPURT_BPU_LIB}")
