package com.nn.functions.loss;

import java.util.List;

public interface LossFunction {
    double apply(List<Double> actual, List<Double> predicted);
    List<Double> derivative(List<Double> actual, List<Double> predicted);
}