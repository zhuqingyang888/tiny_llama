#include "softmax.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>

int main() {
    constexpr float tolerance = 1e-6f;
    const float logits[][2]{
        {1000.0f, 1001.0f},
        {-1000.0f, -999.0f},
        {3.0f, 3.0f},
        {1001.0f, 1000.0f},
        {0.0f, -1000.0f},
    };
    const float expected[][2]{
        {0.2689414f, 0.7310586f},
        {0.2689414f, 0.7310586f},
        {0.5f, 0.5f},
        {0.7310586f, 0.2689414f},
        {1.0f, 0.0f},
    };

    Tensor input(5, 2);
    for (std::size_t row = 0; row < input.rows(); ++row) {
        for (std::size_t col = 0; col < input.cols(); ++col) {
            input.at(row, col) = logits[row][col];
        }
    }

    const Tensor result = softmax(input);
    if (result.rows() != input.rows() || result.cols() != input.cols()) {
        std::cerr << "Softmax changed the tensor shape\n";
        return 1;
    }

    for (std::size_t row = 0; row < result.rows(); ++row) {
        float row_sum = 0.0f;
        for (std::size_t col = 0; col < result.cols(); ++col) {
            const float actual = result.at(row, col);
            if (!(std::fabs(actual - expected[row][col]) <= tolerance)) {
                std::cerr << "Softmax at (" << row << ", " << col << ") expected "
                          << expected[row][col] << ", got " << actual << '\n';
                return 1;
            }
            row_sum += actual;
        }
        if (!(std::fabs(row_sum - 1.0f) <= tolerance)) {
            std::cerr << "Softmax row " << row << " sums to " << row_sum << '\n';
            return 1;
        }
    }

    return 0;
}
