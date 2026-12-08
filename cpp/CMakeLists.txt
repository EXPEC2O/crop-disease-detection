cmake_minimum_required(VERSION 3.18)
project(crop_trainer CXX)
set(CMAKE_CXX_STANDARD 20)

# CMAKE_PREFIX_PATH is now passed via -DCMAKE_PREFIX_PATH at configure time
find_package(Torch REQUIRED)
add_executable(trainer main.cpp tensor.cpp)
target_link_libraries(trainer "${TORCH_LIBRARIES}")
