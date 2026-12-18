#pragma once
#include "IActivationFunction.hpp"

namespace nn {
    class Sigmoid : public IActivationFunction {
    public:
        [[nodiscard]] double Apply(double x) const override;
        [[nodiscard]] double ApplyDerivative(double x) const override;
    };
}
