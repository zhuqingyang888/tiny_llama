#include <stdexcept>
#include <cstddef>
#include "add.hpp"

std::vector<float> add(const std::vector<float>& lhs,const std::vector<float>& rhs) {
    if(lhs.size() != rhs.size()) {
        throw std::invalid_argument("add: size mismatch");
    }

    std::vector<float> result(lhs.size());

    for(std::size_t i = 0; i < lhs.size(); ++i) {
        result[i] = lhs[i] + rhs[i];
    }
    return result;
}

