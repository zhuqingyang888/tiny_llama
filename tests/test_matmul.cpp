#include "matmul.hpp"
#include "tensor.hpp"
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    Tensor mat1(2, 3);
    Tensor mat2(3, 2);
    
    std::vector<float> expected_mat1 = {1,2,3,4,5,6};
    std::vector<float> expected_mat2 = {7,8,9,10,11,12};
    std::vector<float> expected_mat3 = {58,64,139,154};

    for (std::size_t row = 0; row < mat1.rows(); ++row) {
        for (std::size_t col = 0; col < mat1.cols(); ++col) {
            mat1.at(row, col) = expected_mat1[row * mat1.cols() + col];
        }
    }

    for (std::size_t row = 0; row < mat2.rows(); ++row) {
        for (std::size_t col = 0; col < mat2.cols(); ++col) {
            mat2.at(row, col) = expected_mat2[row * mat2.cols() + col];
        }
    }

    Tensor mat3 = matmul(mat1,mat2);

    if(mat3.rows() != mat1.rows() || mat3.cols() != mat2.cols())
    {
        return 1;
    }

    for (std::size_t row = 0; row < mat3.rows(); ++row) {
        for (std::size_t col = 0; col < mat3.cols(); ++col) {
            if(mat3.at(row, col) != expected_mat3[row * mat3.cols() + col]){
                return 1;
            }
        }
    }

    try{
        matmul(mat1,mat3);
        return 1;
    }
    catch(std::invalid_argument& e) {
        std::cerr << e.what() << std::endl;
    }
    return 0;

}