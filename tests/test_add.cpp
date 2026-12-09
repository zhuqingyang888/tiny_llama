#include <iostream>
#include <stdexcept>
#include "add.hpp"

int main() {
    std::vector<float> a = {1, -2, 3};
    std::vector<float> b = {4, 2, -1};
    std::vector<float> c = {};
    std::vector<float> d = {};
    std::vector<float> e = {1};
    std::vector<float> f = {2, 3};
    std::vector<float> result1;
    std::vector<float> result2;


    result1 = add(a,b);
    result2 = add(c,d);
    if(result1 != std::vector<float>{5, 0, 2}) {
        std::cout << "False" << std::endl;
        return 1;
    }
    else {
        std::cout << "true" << std::endl;
    }

    if(result2.size() == 0) {
        std::cout << "true" << std::endl;
    }
    else {
        std::cout << "False" << std::endl;
        return 1;
    }
    try {
        add(e,f);
    }catch(const std::invalid_argument&){
        std::cerr << "发生异常";
        return 0;
    }
    
    return 1;

}