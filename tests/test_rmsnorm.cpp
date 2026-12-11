#include "rmsnorm.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    constexpr float tolerance = 1e-6f;
    Tensor input(2, 2);
    input.at(0, 0) = 1.0f;
    input.at(0, 1) = -1.0f;

    const std::vector<float> weight{1.0f, 2.0f};
    const Tensor result = rmsnorm(input, weight, 3.0f);
    if (result.rows() != 2 || result.cols() != 2) {
        std::cerr << "RMSNorm changed the tensor shape\n";
        return 1;
    }

    const float expected[]{0.5f, -1.0f, 0.0f, 0.0f};
    for (std::size_t row = 0; row < result.rows(); ++row) {
        for (std::size_t col = 0; col < result.cols(); ++col) {
            const float actual = result.at(row, col);
            const float wanted = expected[row * result.cols() + col];
            if (!(std::fabs(actual - wanted) <= tolerance)) {
                std::cerr << "Unexpected RMSNorm value at (" << row << ", " << col
                          << "): expected " << wanted << ", got " << actual << '\n';
                return 1;
            }
        }
    }

    try {
        rmsnorm(input, {1.0f, 2.0f, 3.0f}, 3.0f);
        std::cerr << "Expected mismatched weight size to throw\n";
        return 1;
    } catch (const std::invalid_argument&) {
    }

    const float invalid_eps[]{
        0.0f, -1.0f, std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()
    };
    for (const float eps : invalid_eps) {
        try {
            rmsnorm(input, weight, eps);
            std::cerr << "Expected invalid eps to throw: " << eps << '\n';
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }

    Tensor large_input(1, 1);
    large_input.at(0, 0) = 1e20f;
    const Tensor large_result = rmsnorm(large_input, {1.0f}, 1e-5f);
    if (!(std::fabs(large_result.at(0, 0) - 1.0f) <= tolerance)) {
        std::cerr << "RMSNorm lost a large finite input\n";
        return 1;
    }

    return 0;
}
