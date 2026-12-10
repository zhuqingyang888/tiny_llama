#include <stdexcept>
#include <utility>
#include "tensor.hpp"

Tensor::Tensor(std::size_t rows, std::size_t cols) : rows_(rows), cols_(cols) {
    if(rows == 0 || cols == 0) {
        throw std::invalid_argument("rows or cols can't be zero");
    }

    if(cols > values_.max_size() / rows) {
        throw std::length_error("Tensor is too large");
    }
    std::size_t size = rows * cols;
    values_.resize(size, 0.0f);
}

//移动构造函数
Tensor::Tensor(Tensor&& other) noexcept
    : rows_(std::exchange(other.rows_, 0)), cols_(std::exchange(other.cols_, 0)) {
    values_.swap(other.values_);
}
//重载赋值
Tensor& Tensor::operator=(Tensor other) noexcept {
    std::swap(rows_, other.rows_);
    std::swap(cols_, other.cols_);
    values_.swap(other.values_);
    return *this;
}

std::size_t Tensor::rows() const {
    return rows_;
}

std::size_t Tensor::cols() const {
    return cols_;
}

std::size_t Tensor::size() const {
    return values_.size();
}

float& Tensor::at(std::size_t row, std::size_t col) {
    if (row >= rows_ || col >= cols_) {
        throw std::out_of_range("illegal index");
    }

    return values_[row * cols_ + col];
}

const float& Tensor::at(std::size_t row, std::size_t col) const{
    if (row >= rows_ || col >= cols_) {
        throw std::out_of_range("illegal index");
    }

    return values_[row * cols_ + col];
}

const float* Tensor::data() const {
    return values_.data();
}