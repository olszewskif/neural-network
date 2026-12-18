#include "Activation.hpp"

namespace nn {
    Activation::Activation(const IActivationFunction &f)
        : f(f) {
    }

    Eigen::MatrixXd Activation::Forward(Eigen::MatrixXd z) {
        this->z = std::move(z);
        return this->z.unaryExpr([this](const double x) {
            return f.Apply(x);
        });
    }

    Eigen::MatrixXd Activation::Backward(const Eigen::MatrixXd& da) {
        Eigen::MatrixXd dz{z.rows(), z.cols()};
        for (Eigen::Index i = 0; i < z.size(); ++i) {
            dz(i) = f.ApplyDerivative(z(i)) * da(i);
        }
        return dz;
    }
}
