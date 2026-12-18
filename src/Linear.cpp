#include "Linear.hpp"

namespace nn {

    Linear::Linear(std::uint32_t inputNeurons, std::uint32_t outputNeurons, bool useBias, double alpha)
        : Linear(Eigen::MatrixXd::Random(inputNeurons, outputNeurons), useBias, alpha) {
    }

    Linear::Linear(Eigen::MatrixXd weights, bool useBias, double alpha)
        : w(std::move(weights)), b(Eigen::RowVectorXd::Random(w.cols())), useBias(useBias), alpha(alpha) {
    }

    Eigen::MatrixXd Linear::Forward(Eigen::MatrixXd a) {
        this->a = std::move(a);
        Eigen::MatrixXd z = this->a * this->w;

        if (useBias) {
            return z.rowwise() + b;
        }
        return z;
    }

    Eigen::MatrixXd Linear::Backward(const Eigen::MatrixXd& dz) {
        Eigen::MatrixXd dw = this->a.transpose() * dz;
        Eigen::MatrixXd da = dz * this->w.transpose();

        for (Eigen::Index i = 0; i < w.size(); ++i) {
            w(i) -= dw(i) * alpha;
        }

        if (useBias) {
            Eigen::MatrixXd db = dz.colwise().sum();
            for (Eigen::Index i = 0; i < b.size(); ++i) {
                b(i) -= db(i) * alpha;
            }
        }

        return da;
    }
}
