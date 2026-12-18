#pragma once
#include "ILossFunction.hpp"

namespace nn {
    class BinaryCrossEntropy : public ILossFunction {
    public:
        LossResult Execute(const Eigen::MatrixXd& y, const Eigen::MatrixXd& z) override;
    private:
        static double Sigmoid(double x);
    };
}
