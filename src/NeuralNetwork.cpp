#include "NeuralNetwork.hpp"

#include "Activation.hpp"
#include "Linear.hpp"

namespace nn {

    NeuralNetwork::NeuralNetwork(const std::vector<std::uint32_t>& network, const IActivationFunction& f, double alpha)
        : layerCount(network.size()), componentCount(network.size() - 1) {

        for (int i = 0; i < layerCount - 2; ++i) {
            AddLayer(std::make_unique<Linear>(Eigen::MatrixXd::Random(network[i], network[i + 1]), alpha));
            AddLayer(std::make_unique<Activation>(f));
        }
        AddLayer(std::make_unique<Linear>(Eigen::MatrixXd::Random(network[layerCount - 2], network[layerCount - 1]), alpha));
    }

    Eigen::MatrixXd NeuralNetwork::Forward(const Eigen::MatrixXd& x) {
        Eigen::MatrixXd out = x;

        for (auto& layer : layers) {
            out = layer->Forward(out);
        }

        return out;
    }

    void NeuralNetwork::Backward(const Eigen::MatrixXd &dz) {
        Eigen::MatrixXd in = dz;

        for (int i = layers.size() - 1; i >= 0; --i) {
            in = layers[i]->Backward(in);
        }
    }

    void NeuralNetwork::AddLayer(std::unique_ptr<ILayer> layer) {
        this->layers.emplace_back(std::move(layer));
    }
}
