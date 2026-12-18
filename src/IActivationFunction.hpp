#pragma once

namespace nn {
    class IActivationFunction {
    public:
        virtual ~IActivationFunction() = default;
        [[nodiscard]] virtual double Apply(double x) const = 0;
        [[nodiscard]] virtual double ApplyDerivative(double x) const = 0;
    };
}