package com.nn.functions.activation;

public interface ActivationFunction {
    double apply(double z);
    double derivative(double z);
}