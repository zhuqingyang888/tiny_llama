#include "rope.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

bool check_row(const Tensor& result, std::size_t row, const std::array<float, 4>& expected) {
    constexpr float tolerance = 1e-6f;
    if (row >= result.rows() || result.cols() != expected.size()) {
        std::cerr << "Unexpected RoPE result shape\n";
        return false;
    }
    for (std::size_t col = 0; col < expected.size(); ++col) {
        const float actual = result.at(row, col);
        if (!(std::fabs(actual - expected[col]) <= tolerance)) {
            std::cerr << "RoPE at (" << row << ", " << col << ") expected "
                      << expected[col] << ", got " << actual << '\n';
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    Tensor input(2, 4);
    for (std::size_t row = 0; row < input.rows(); ++row) {
        input.at(row, 0) = 1.0f;
        input.at(row, 2) = 1.0f;
    }

    const Tensor batch = rope(input, 0);
    const std::array<float, 4> position_one{0.5403023f, 0.8414710f, 0.9999500f, 0.0099998f};
    if (batch.rows() != input.rows()) {
        std::cerr << "RoPE changed the number of rows\n";
        return 1;
    }
    if (!check_row(batch, 0, {1.0f, 0.0f, 1.0f, 0.0f}) ||
        !check_row(batch, 1, position_one)) {
        return 1;
    }

    Tensor single(1, 4);
    single.at(0, 0) = 1.0f;
    single.at(0, 2) = 1.0f;
    const Tensor decoded = rope(single, 1);
    if (decoded.rows() != single.rows() ||
        !check_row(decoded, 0, {batch.at(1, 0), batch.at(1, 1), batch.at(1, 2), batch.at(1, 3)})) {
        std::cerr << "Single-token RoPE did not match the batched token at the same position\n";
        return 1;
    }

    single.at(0, 0) = 0.0f;
    single.at(0, 1) = 1.0f;
    single.at(0, 2) = 0.0f;
    single.at(0, 3) = 1.0f;
    const Tensor custom = rope(single, 1, 100.0f);
    if (!check_row(custom, 0, {-0.8414710f, 0.5403023f, -0.0998334f, 0.9950042f})) {
        return 1;
    }

    try {
        rope(Tensor(1, 3), 0);
        std::cerr << "Expected odd head dimension to throw\n";
        return 1;
    } catch (const std::invalid_argument&) {
    }

    const float invalid_theta[]{
        0.0f, -1.0f, std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };
    for (const float theta : invalid_theta) {
        try {
            rope(single, 1, theta);
            std::cerr << "Expected invalid theta to throw: " << theta << '\n';
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }

    return 0;
}
