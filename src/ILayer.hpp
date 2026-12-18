#pragma once
#include <Eigen/Dense>

namespace nn {
    class ILayer {
    public:
        virtual ~ILayer() = default;
        virtual Eigen::MatrixXd Forward(Eigen::MatrixXd a) = 0;
        virtual Eigen::MatrixXd Backward(const Eigen::MatrixXd& da) = 0;
    };
}
