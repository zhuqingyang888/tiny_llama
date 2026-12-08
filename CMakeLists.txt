cmake_minimum_required(VERSION 3.16)
#声明工程的名称
project(tiny_llama)
#声明生成的目标文件和目标文件所依赖的代码文件
add_executable(tiny_llama main.cpp)

target_compile_features(tiny_llama PRIVATE cxx_std_17)

enable_testing()
add_test(NAME smoke_test COMMAND tiny_llama)