cmake_minimum_required(VERSION 3.24)
project(fluid_cuda LANGUAGES CXX CUDA)

set(PYBIND11_FINDPYTHON ON)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_fluid_cuda NO_EXTRAS cuda_bindings.cpp cuda_stepper.cu)
if(MSVC)
    target_compile_options(_fluid_cuda PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor,/utf-8>"
    )
endif()
set_target_properties(_fluid_cuda PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_RUNTIME_LIBRARY Static
    LIBRARY_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/../fluid/$<0:>"
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/../fluid/$<0:>"
)
