#include "softmax.hpp"
#include "tensor.hpp"
#include <cmath>

Tensor softmax(const Tensor& input) {
    std::size_t rows = input.rows();
    std::size_t cols = input.cols();
    Tensor output(rows,cols);
    
    std::vector<float> max_value(rows);
    for(std::size_t i = 0; i < rows; ++i) {
        max_value[i] = input.at(i,0);
        for(std::size_t j = 0; j < cols; ++j) {
            max_value[i] = input.at(i,j) > max_value[i] ? input.at(i,j) : max_value[i];
        }
    }

    std::vector<float> sum(rows, 0.0f);
    for(std::size_t i = 0; i < rows; ++i) {
        for(std::size_t j = 0; j < cols; ++j) {
            output.at(i,j) = std::exp(input.at(i,j) - max_value[i]);
            sum[i] += output.at(i,j);
        }
    }

    for(std::size_t i = 0; i < rows; ++i) {
        for(std::size_t j = 0; j < cols; ++j) {
            output.at(i,j) = output.at(i,j) / sum[i];
        }
    }

    return output;
}