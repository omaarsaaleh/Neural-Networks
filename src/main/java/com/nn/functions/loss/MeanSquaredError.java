package com.nn.functions.loss;

import java.util.ArrayList;
import java.util.List;

public class MeanSquaredError implements LossFunction {
    @Override
    public double apply(List<Double> actual, List<Double> predicted) {
        if (actual.size() != predicted.size()) {
            throw new IllegalArgumentException("Actual and predicted must be the same size");
        }
        if (actual.isEmpty()) {
            throw new IllegalArgumentException("Empty input lists");
        }

        int n = actual.size();
        double sum = 0;
        for (int i = 0; i < n; i++) {
            sum += Math.pow(predicted.get(i) - actual.get(i), 2);
        }
        return sum / n;
    }

    @Override
    public List<Double> derivative(List<Double> actual, List<Double> predicted) {
        int n = actual.size();
        List<Double> derivatives = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            derivatives.add(2.0 * (predicted.get(i) - actual.get(i)) / n);
        }
        return derivatives;
    }
}