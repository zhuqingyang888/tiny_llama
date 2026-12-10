#pragma once
#include <cstddef>
#include <vector>

class Tensor {
    private:
        std::size_t rows_ = 0;
        std::size_t cols_ = 0;
        std::vector<float> values_;
    public:
        Tensor(std::size_t rows, std::size_t cols);
        Tensor(const Tensor&) = default;
        // A moved-from tensor has shape 0 x 0 and holds no elements.
        Tensor(Tensor&& other) noexcept;
        Tensor& operator=(Tensor other) noexcept;

        std::size_t rows() const;

        std::size_t cols() const;

        std::size_t size() const;

        float& at(std::size_t row, std::size_t col);

        const float& at(std::size_t row, std::size_t col) const;

        const float* data() const;

};