cmake_minimum_required(VERSION 3.24)
project(ALPRGoogleTests LANGUAGES CXX)

enable_testing()
find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
find_package(GTest CONFIG QUIET)

if(NOT TARGET GTest::gtest_main)
    include(FetchContent)
    set(BUILD_GMOCK OFF CACHE BOOL "Build GoogleMock" FORCE)
    if(MSVC)
        set(gtest_force_shared_crt ON CACHE BOOL "Use the MSVC DLL runtime" FORCE)
    endif()
    FetchContent_Declare(
        googletest
        URL https://codeload.github.com/google/googletest/tar.gz/refs/tags/v1.17.0
        URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(googletest)
endif()

add_executable(alpr_google_tests test_python_results.cpp)
target_compile_features(alpr_google_tests PRIVATE cxx_std_17)
target_link_libraries(alpr_google_tests PRIVATE GTest::gtest_main)

# Generate fresh observations before the GoogleTest cases read them.
add_test(
    NAME generate_python_results
    COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/export_python_results.py"
            "${CMAKE_CURRENT_BINARY_DIR}/python-results.txt"
)
set_tests_properties(generate_python_results PROPERTIES FIXTURES_SETUP python_results)

include(GoogleTest)
gtest_discover_tests(
    alpr_google_tests
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    PROPERTIES FIXTURES_REQUIRED python_results
)
