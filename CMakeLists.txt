cmake_minimum_required(VERSION 3.16)
#声明工程的名称
project(tiny_llama)
#声明生成的目标文件和目标文件所依赖的代码文件
add_executable(tiny_llama main.cpp)

target_compile_features(tiny_llama PRIVATE cxx_std_17)

enable_testing()
add_test(NAME smoke_test COMMAND tiny_llama)


add_library(tiny_llama_ops STATIC src/add.cpp src/tensor.cpp src/matmul.cpp src/rmsnorm.cpp src/softmax.cpp src/rope.cpp)
target_include_directories(tiny_llama_ops PUBLIC include)
target_compile_features(tiny_llama_ops PUBLIC cxx_std_17)

add_executable(test_add tests/test_add.cpp)
target_link_libraries(test_add PRIVATE tiny_llama_ops)
add_test(NAME add_cpu COMMAND test_add)

add_executable(test_tensor tests/test_tensor.cpp)
target_link_libraries(test_tensor PRIVATE tiny_llama_ops)
add_test(NAME tensor COMMAND test_tensor)

add_executable(test_matmul tests/test_matmul.cpp)
target_link_libraries(test_matmul PRIVATE tiny_llama_ops)
add_test(NAME matmul_cpu COMMAND test_matmul)

add_executable(test_rmsnorm tests/test_rmsnorm.cpp)
target_link_libraries(test_rmsnorm PRIVATE tiny_llama_ops)
add_test(NAME rmsnorm_cpu COMMAND test_rmsnorm)

add_executable(test_softmax tests/test_softmax.cpp)
target_link_libraries(test_softmax PRIVATE tiny_llama_ops)
add_test(NAME softmax_cpu COMMAND test_softmax)

add_executable(test_rope tests/test_rope.cpp)
target_link_libraries(test_rope PRIVATE tiny_llama_ops)
add_test(NAME rope_cpu COMMAND test_rope)
