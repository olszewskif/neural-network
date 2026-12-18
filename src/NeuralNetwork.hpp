#pragma once
#include <cstdint>
#include <vector>

#include "IActivationFunction.hpp"
#include "ILayer.hpp"

namespace nn {
    class NeuralNetwork {
    public:
        NeuralNetwork() = default;
        NeuralNetwork(const std::vector<std::uint32_t>& network, const IActivationFunction& f, double alpha = 0.5);

        Eigen::MatrixXd Forward(const Eigen::MatrixXd& x);
        void Backward(const Eigen::MatrixXd& dz);

        void AddLayer(std::unique_ptr<ILayer> layer);
    private:
        std::vector<std::unique_ptr<ILayer>> layers;
        std::uint32_t layerCount{};
        std::uint32_t componentCount{};
    };
}
