#pragma once
#include "ILayer.hpp"
#include "Eigen/Core"

namespace nn {

    class Linear : public ILayer {
    public:
        Linear(std::uint32_t inputNeurons, std::uint32_t outputNeurons, bool useBias = true, double alpha = 0.5);
        Linear(Eigen::MatrixXd weights, bool useBias = true, double alpha = 0.5);
        [[nodiscard]] Eigen::MatrixXd Forward(Eigen::MatrixXd a) override;
        [[nodiscard]] Eigen::MatrixXd Backward(const Eigen::MatrixXd& dz) override;
    private:
        Eigen::MatrixXd a{};
        Eigen::MatrixXd w{};
        Eigen::RowVectorXd b{};
        bool useBias{};
        double alpha{};
    };
}
