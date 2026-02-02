package com.nn.functions.activation;

public class Linear implements ActivationFunction{
    @Override
    public double apply(double z) {
        return z;
    }

    @Override
    public double derivative(double z) {
        return 1;
    }
}