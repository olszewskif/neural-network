#include <ctime>
#include <iostream>
#include <Eigen/Dense>

double sigmoid(double x) {
    return 1.0 / (1 + std::exp(-x));
}

double sigmoid_deriv(double x) {
    return sigmoid(x) * (1 - sigmoid(x));
}

double mse(const Eigen::MatrixXd& y, const Eigen::MatrixXd& y_pred) {
    if (y.rows() != y_pred.rows() || y.cols() != y_pred.cols()) {
        throw std::runtime_error("Matrices need to be the same size to calculate MSE!");
    }

    double loss = 0.0;
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        loss += (y(i) - y_pred(i)) * (y(i) - y_pred(i));
    }
    return loss / (2.0 * y.size());
}

double mse_deriv(double y, double y_pred) {
    return y_pred - y;
}

double cross_entropy(double y, double y_pred) {
    return -(y * std::log(y_pred) + (1 - y) * std::log(1 - y_pred));
}

double cross_entropy(const Eigen::MatrixXd& y, const Eigen::MatrixXd& y_pred) {
    if (y.rows() != y_pred.rows() || y.cols() != y_pred.cols()) {
        throw std::runtime_error("Matrices need to be the same size to calculate MSE!");
    }

    double loss = 0.0;
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        loss += cross_entropy(y(i), y_pred(i));
    }
    return loss / y.size();
}

double cross_entropy_deriv(double y, double y_pred) {
    return (y_pred - y) / (y_pred - y_pred * y_pred);
}

int main() {
    std::srand(static_cast<unsigned int>(std::time(nullptr)));

    constexpr int INPUT_NEURONS = 2;
    constexpr int HIDDEN_NEURONS = 2;
    constexpr int OUTPUT_NEURONS = 1;
    constexpr int BIAS_NEURONS = 1;
    constexpr int DATA_BATCH_SIZE = 4;

    const double alpha = 1.0;
    const int epochs = 1000;
    const int prints = 10;

    // Expected output
    Eigen::Vector4d y{0.0, 1.0, 1.0, 0.0};

    // Input
    Eigen::MatrixX2d x{
        {0.0, 0.0},
        {0.0, 1.0},
        {1.0, 0.0},
        {1.0, 1.0}
    };

    // Init random weights
    Eigen::MatrixXd w0 = Eigen::MatrixXd::Random(INPUT_NEURONS + BIAS_NEURONS, HIDDEN_NEURONS);
    Eigen::MatrixXd w1 = Eigen::MatrixXd::Random(HIDDEN_NEURONS + BIAS_NEURONS, OUTPUT_NEURONS);

    Eigen::MatrixXd a0{x.rows(), x.cols() + BIAS_NEURONS};
    Eigen::MatrixXd z0{DATA_BATCH_SIZE, HIDDEN_NEURONS};
    Eigen::MatrixXd a1{DATA_BATCH_SIZE, HIDDEN_NEURONS};
    Eigen::MatrixXd a1_bias{a1.rows(), a1.cols() + BIAS_NEURONS};
    Eigen::MatrixXd z1{DATA_BATCH_SIZE, OUTPUT_NEURONS};
    Eigen::MatrixXd y_pred{DATA_BATCH_SIZE, OUTPUT_NEURONS};

    // Gradients
    Eigen::MatrixXd dy_pred{y_pred.rows(), y_pred.cols()};
    Eigen::MatrixXd dz1{z1.rows(), z1.cols()};
    Eigen::MatrixXd dw1{w1.rows(), w1.cols()};
    Eigen::MatrixXd da1{a1.rows(), a1.cols()};
    Eigen::MatrixXd dz0{z0.rows(), z0.cols()};
    Eigen::MatrixXd dw0{w0.rows(), w0.cols()};

    // Input layer extended with bias node
    a0 << x, Eigen::Vector4d::Constant(1);

    for (int epoch = 0; epoch < epochs; ++epoch) {
        // Forward pass
        // Calculate pre-activation
        z0 = a0 * w0;

        // Apply sigmoid to each element
        a1 = z0.unaryExpr([](double x) { return sigmoid(x); });

        // Add bias column
        a1_bias << a1, Eigen::Vector4d::Constant(1.0);

        // Calculate pre-activation
        z1 = a1_bias * w1;

        // Apply sigmoid to each element
        y_pred = z1.unaryExpr([](double x) { return sigmoid(x); });

        // Calculate and print loss
        double loss = cross_entropy(y, y_pred);
        if (epoch == 0 || epoch % (epochs / prints) == 0) {
            std::cout << loss << "\n";
        }

        // Backprop
        for (Eigen::Index i = 0; i < y_pred.size(); ++i) {
            dy_pred(i) = cross_entropy_deriv(y(i), y_pred(i));
        }

        for (Eigen::Index i = 0; i < z1.size(); ++i) {
            dz1(i) = sigmoid_deriv(z1(i)) * dy_pred(i);
        }

        dw1 = a1_bias.transpose() * dz1;
        da1 = dz1 * w1.transpose();

        for (Eigen::Index i = 0; i < z0.size(); ++i) {
            dz0(i) = sigmoid_deriv(z0(i)) * da1(i);
        }

        dw0 = a0.transpose() * dz0;

        // Adjust weights
        for (Eigen::Index i = 0; i < w0.size(); ++i) {
            w0(i) -= dw0(i) * alpha;
        }

        for (Eigen::Index i = 0; i < w1.size(); ++i) {
            w1(i) -= dw1(i) * alpha;
        }
    }

    std::cout << "\nTARGET:\n" << y << "\n\nRESULT:\n" << y_pred << "\n";
}