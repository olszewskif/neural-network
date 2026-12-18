cmake_minimum_required(VERSION 4.4)
project(neural_network_backprop)

set(CMAKE_CXX_STANDARD 20)

include(FetchContent)
set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
        Eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG 5.0.1
        GIT_SHALLOW TRUE
        EXCLUDE_FROM_ALL
)
FetchContent_MakeAvailable(Eigen)

add_executable(neural_network_backprop main.cpp
        src/NeuralNetwork.cpp
        src/NeuralNetwork.hpp
        src/ILossFunction.hpp
        src/BinaryCrossEntropy.cpp
        src/BinaryCrossEntropy.hpp
        src/Linear.cpp
        src/Linear.hpp
        src/Activation.cpp
        src/Activation.hpp
        src/IActivationFunction.hpp
        src/Sigmoid.cpp
        src/Sigmoid.hpp
        src/ILayer.hpp
)
target_link_libraries(neural_network_backprop PRIVATE Eigen3::Eigen)