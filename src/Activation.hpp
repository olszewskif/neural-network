#pragma once
#include "IActivationFunction.hpp"
#include "ILayer.hpp"
#include "Eigen/Core"

namespace nn {
    class Activation : public ILayer {
    public:
        explicit Activation(const IActivationFunction& f);
        [[nodiscard]] Eigen::MatrixXd Forward(Eigen::MatrixXd z) override;
        [[nodiscard]] Eigen::MatrixXd Backward(const Eigen::MatrixXd& da) override;
    private:
        Eigen::MatrixXd z{};
        const IActivationFunction& f;
    };
}
