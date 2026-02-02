package com.nn.functions.loss;

import java.util.ArrayList;
import java.util.List;

public class CrossEntropy implements LossFunction {

    @Override
    public double apply(List<Double> actual, List<Double> predicted) {
        if (actual.size() != predicted.size()) {
            throw new IllegalArgumentException("Actual and predicted must be the same size");
        }
        if (actual.isEmpty()) {
            throw new IllegalArgumentException("Empty input");
        }

        double sum = 0;
        for (int i = 0; i < actual.size(); i++) {
            sum += -actual.get(i) * Math.log(predicted.get(i));
        }
        return sum;
    }

    @Override
    public List<Double> derivative(List<Double> actual, List<Double> predicted) {
        if (actual.size() != predicted.size()) {
            throw new IllegalArgumentException("Actual and predicted must be the same size");
        }
        if (actual.isEmpty()) {
            throw new IllegalArgumentException("Empty input");
        }

        int n = actual.size();
        List<Double> dLoss = new ArrayList<>(n);

        for (int i = 0; i < n; i++) {
            dLoss.add(predicted.get(i) - actual.get(i));
        }
        return dLoss;
    }
}
