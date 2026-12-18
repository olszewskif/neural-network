#include <ctime>
#include <iostream>

#include "src/Activation.hpp"
#include "src/BinaryCrossEntropy.hpp"
#include "src/Linear.hpp"
#include "src/NeuralNetwork.hpp"
#include "src/Sigmoid.hpp"


int main() {
    std::srand(static_cast<unsigned int>(std::time(nullptr)));

    Eigen::MatrixXd x{
        {0.0, 0.0},
        {0.0, 1.0},
        {1.0, 0.0},
        {1.0, 1.0}
    };

    Eigen::Vector4d y{
        0.0,
        1.0,
        1.0,
        0.0
    };

    nn::Sigmoid sigmoid{};
    nn::NeuralNetwork nn{};
    nn.AddLayer(std::make_unique<nn::Linear>(2, 2));
    nn.AddLayer(std::make_unique<nn::Activation>(sigmoid));
    nn.AddLayer(std::make_unique<nn::Linear>(2, 1));
    nn::BinaryCrossEntropy bce{};

    for (int epoch = 0; epoch < 10000; ++epoch) {
        Eigen::MatrixXd z = nn.Forward(x);
        auto [dz, loss] = bce.Execute(y, z);

        if (epoch % 1000 == 0) {
            std::cout << loss << "\n";
        }

        nn.Backward(dz);
    }

    Eigen::MatrixXd z = nn.Forward(x);
    Eigen::MatrixXd y_hat = z.unaryExpr([sigmoid](double x) {
        return sigmoid.Apply(x);
    });
    std::cout << "\nTARGET:\n" << y << "\n\nRESULT:\n" << y_hat << "\n";

}