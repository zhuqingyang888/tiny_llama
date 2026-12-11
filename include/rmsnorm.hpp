#pragma once
#include "tensor.hpp"
#include <vector>


Tensor rmsnorm(const Tensor& input, const std::vector<float>& weight, float eps);