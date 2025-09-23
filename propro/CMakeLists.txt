# 最低 CMake 版本要求
cmake_minimum_required(VERSION 3.10)

# 设置项目名称
project(MyOpenCVProject)

# 使用 OpenCV 库
find_package(OpenCV REQUIRED)

# 添加可执行文件
add_executable(main main.cpp)

# 链接 OpenCV 库
target_link_libraries(main ${OpenCV_LIBS})

set(CMAKE_CXX_FLAGS_DEBUG "-g")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_BUILD_TYPE "Debug")

# 手动指定 OpenCV 的路径
set(OpenCV_DIR "/usr/lib/x86_64-linux-gnu/cmake/opencv4")

# 查找 OpenCV 包
find_package(OpenCV REQUIRED)

# 如果成功找到 OpenCV，则链接 OpenCV 库
if(OpenCV_FOUND)
    message(STATUS "Found OpenCV: ${OpenCV_INCLUDE_DIRS}")
    target_link_libraries(main ${OpenCV_LIBS})
else()
    message(FATAL_ERROR "OpenCV not found")
endif()
