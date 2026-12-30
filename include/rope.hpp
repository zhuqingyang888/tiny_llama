#pragma once
#include "tensor.hpp"

Tensor rope(const Tensor& input, std::size_t start_pos, float theta = 10000.0f);