if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.20)
    project(LibriSpeechNative LANGUAGES C)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

set(LIBRISPEECH_CORE_SOURCES
        src/audio_io.c
        src/framing.c
        src/fft.c
        src/spectral.c
        src/vad.c
        src/noise_psd.c
        src/wiener.c
        src/filterbank.c
        src/mfcc.c
)

add_library(librispeech_native STATIC
        ${LIBRISPEECH_CORE_SOURCES}
)

target_include_directories(librispeech_native
        PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(NOT MSVC)
    target_link_libraries(librispeech_native PUBLIC m)
endif()

add_executable(librispeech_analysis
        tests/librispeech_analysis.c
)

target_link_libraries(librispeech_analysis
        PRIVATE
        librispeech_native
)

add_executable(enhance_demo
        tests/enhance_demo.c
)

target_link_libraries(enhance_demo
        PRIVATE
        librispeech_native
)
