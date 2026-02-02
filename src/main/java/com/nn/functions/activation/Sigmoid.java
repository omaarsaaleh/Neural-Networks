package com.nn.functions.activation;

public class Sigmoid implements ActivationFunction{
    @Override
    public double apply(double x) {
        return 1 / (1 + Math.exp(-x));
    }
    @Override
    public double derivative(double z) {
        double sigmoid = apply(z);
        return sigmoid * (1 - sigmoid);
    }
}