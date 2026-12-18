#include "Sigmoid.hpp"

#include <cmath>

namespace nn {
    double Sigmoid::Apply(double x) const {
        return 1.0 / (1.0 + std::exp(-x));
    }

    double Sigmoid::ApplyDerivative(double x) const {
        return Apply(x) * (1 - Apply(x));
    }
}
