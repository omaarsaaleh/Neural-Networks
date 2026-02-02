# Neural Networks

A lightweight, **scratch-built** (no external libraries used) Java library for building, training, and evaluating neural networks. 

## Project Structure

The codebase is organized into logical components to keep things modular and easy to understand:

  - **`functions`**: Activation functions (like Sigmoid), loss functions (like MSE), and weight initializers.
  - **`optimizers`**: Optimization algorithms, such as Gradient Descent.
  - **`preprocessing`**: Tools for data preparation, including scaling and missing value imputation.
  - **`scoring`**: Metrics for evaluating model performance, such as R2 score.
  - **`NeuralNetwork`**: The main class that ties everything together.
  - **`NeuralNetworkBuilder`**: A fluent interface for easily constructing networks.

Check the `src/main/java/com/Main.java` file for a full end-to-end example using a sample CSV dataset.
