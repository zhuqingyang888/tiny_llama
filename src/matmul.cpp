#include <stdexcept>
#include "matmul.hpp"

Tensor matmul(const Tensor& lhs, const Tensor& rhs) {
    if(lhs.cols() != rhs.rows()) {
        throw std::invalid_argument("Matrix multiplication is invalid");
    }

    Tensor result(lhs.rows(), rhs.cols());

    for(std::size_t i = 0; i < lhs.rows(); i++) {
        for (std::size_t j = 0 ; j < rhs.cols(); j++) {
            float sum = 0;
            for(std::size_t k = 0; k < lhs.cols(); k++) {
                sum += lhs.at(i,k) * rhs.at(k,j);
            }
            result.at(i,j) = sum;
        }
    }

    return result;
}