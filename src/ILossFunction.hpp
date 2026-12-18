#pragma once
#include "Eigen/Dense"

namespace nn {

    struct LossResult {
        Eigen::MatrixXd dz;
        double loss;
    };

    class ILossFunction {
    public:
        virtual ~ILossFunction() = default;
        virtual LossResult Execute(const Eigen::MatrixXd& y, const Eigen::MatrixXd& z) = 0;
    };

}
