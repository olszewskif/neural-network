#include "BinaryCrossEntropy.hpp"

namespace nn {

    LossResult BinaryCrossEntropy::Execute(const Eigen::MatrixXd &y, const Eigen::MatrixXd &z) {
        Eigen::MatrixXd y_hat = z.unaryExpr([](double x) {
            return Sigmoid(x);
        });

        double loss = 0.0;
        for (Eigen::Index i = 0; i < y.size(); ++i) {
            loss += -(y(i) * std::log(y_hat(i)) + (1 - y(i)) * std::log(1 - y_hat(i)));
        }
        loss = loss / y.size();

        return {(y_hat - y) / z.rows(), loss};
    }

    double BinaryCrossEntropy::Sigmoid(double x) {
        return 1.0 / (1.0 + std::exp(-x));
    }
}
