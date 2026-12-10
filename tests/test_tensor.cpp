#include <array>
#include <iostream>
#include <stdexcept>
#include <utility>
#include "tensor.hpp"

int main() {
    Tensor tensor(2, 3);
    const std::array<float, 6> expected{10, 11, 12, 20, 21, 22};

    if (tensor.rows() != 2 || tensor.cols() != 3 || tensor.size() != expected.size()) {
        std::cerr << "Unexpected tensor shape or size\n";
        return 1;
    }

    for (std::size_t i = 0; i < tensor.size(); ++i) {
        if (tensor.data()[i] != 0.0f) {
            std::cerr << "Element " << i << " was not initialized to zero\n";
            return 1;
        }
    }

    for (std::size_t row = 0; row < tensor.rows(); ++row) {
        for (std::size_t col = 0; col < tensor.cols(); ++col) {
            tensor.at(row, col) = expected[row * 3 + col];
        }
    }

    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (tensor.data()[i] != expected[i]) {
            std::cerr << "Unexpected row-major value at index " << i << '\n';
            return 1;
        }
    }

    try {
        tensor.at(0, 3);
        std::cerr << "Expected an out-of-range column to throw\n";
        return 1;
    } catch (const std::out_of_range&) {
    }

    try {
        tensor.at(2, 0);
        std::cerr << "Expected an out-of-range row to throw\n";
        return 1;
    } catch (const std::out_of_range&) {
    }

    try {
        Tensor invalid(0, 3);
        std::cerr << "Expected a zero dimension to throw\n";
        return 1;
    } catch (const std::invalid_argument&) {
    }

    Tensor copy = tensor;
    Tensor moved = std::move(tensor);
    Tensor assigned(1, 1);
    assigned = std::move(moved);

    if (assigned.rows() != 2 || assigned.cols() != 3 || assigned.size() != expected.size()) {
        std::cerr << "Move did not preserve tensor shape\n";
        return 1;
    }

    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (assigned.data()[i] != expected[i] || copy.data()[i] != expected[i]) {
            std::cerr << "Move or copy lost the value at index " << i << '\n';
            return 1;
        }
    }

    for (Tensor* source : {&tensor, &moved}) {
        if (source->rows() != 0 || source->cols() != 0 || source->size() != 0) {
            std::cerr << "Moved-from tensor should be empty\n";
            return 1;
        }
        try {
            source->at(0, 0);
            std::cerr << "Expected access to a moved-from tensor to throw\n";
            return 1;
        } catch (const std::out_of_range&) {
        }
    }

    moved = copy;
    moved.at(1, 2) = -1.0f;
    if (moved.rows() != 2 || moved.cols() != 3 || copy.at(1, 2) != 22.0f) {
        std::cerr << "Copy assignment should restore the shape and own its storage\n";
        return 1;
    }

    const Tensor& read_only = assigned;
    if (read_only.at(1, 2) != 22.0f) {
        std::cerr << "Unexpected value from const Tensor\n";
        return 1;
    }

    return 0;
}
