package com.nn.functions.activation;

public class Tanh implements ActivationFunction {
    @Override
    public double apply(double z) {
        return Math.tanh(z);
    }
    @Override
    public double derivative(double z) {
        double tanh = apply(z);
        return 1 - tanh * tanh;
    }
}