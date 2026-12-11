#include "rmsnorm.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>

Tensor rmsnorm(const Tensor& input, const std::vector<float>& weight, float eps) {
    if (weight.size() != input.cols()) {
        throw std::invalid_argument("rmsnorm: weight size must match input columns");
    }
    if (!std::isfinite(eps) || eps <= 0.0f) {
        throw std::invalid_argument("rmsnorm: eps must be finite and positive");
    }

    const std::size_t rows = input.rows();
    const std::size_t cols = input.cols();
    Tensor output(rows, cols);

    for (std::size_t row = 0; row < rows; ++row) {
        double square_sum = 0.0;
        for (std::size_t col = 0; col < cols; ++col) {
            const double value = input.at(row, col);
            square_sum += value * value;
        }
        const double mean_square = square_sum / static_cast<double>(cols);
        const double denominator = std::sqrt(mean_square + eps);

        for (std::size_t col = 0; col < cols; ++col) {
            const double normalized = input.at(row, col) / denominator;
            output.at(row, col) = static_cast<float>(normalized * weight[col]);
        }
    }

    return output;
}
