#include "rope.hpp"

#include <cmath>
#include <stdexcept>

Tensor rope(const Tensor& input, std::size_t start_pos, float theta) {
    const std::size_t rows = input.rows();
    const std::size_t cols = input.cols();
    if (cols % 2 != 0) {
        throw std::invalid_argument("rope: head dimension must be even");
    }
    if (!std::isfinite(theta) || theta <= 0.0f) {
        throw std::invalid_argument("rope: theta must be finite and positive");
    }

    Tensor output(rows, cols);
    for (std::size_t row = 0; row < rows; ++row) {
        const double position = static_cast<double>(start_pos) + static_cast<double>(row);
        for (std::size_t col = 0; col < cols; col += 2) {
            const double exponent = static_cast<double>(col) / static_cast<double>(cols);
            const double angle = position * std::pow(static_cast<double>(theta), -exponent);
            const double cosine = std::cos(angle);
            const double sine = std::sin(angle);
            const double x = input.at(row, col);
            const double y = input.at(row, col + 1);

            output.at(row, col) = static_cast<float>(x * cosine - y * sine);
            output.at(row, col + 1) = static_cast<float>(x * sine + y * cosine);
        }
    }

    return output;
}
