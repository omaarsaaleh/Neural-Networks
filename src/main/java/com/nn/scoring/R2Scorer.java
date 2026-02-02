package com.nn.scoring;

import java.util.List;

public class R2Scorer implements Scorer {

    @Override
    public double apply(List<Double> actual, List<Double> predicted) {
        if (actual.size() != predicted.size()) {
            throw new IllegalArgumentException("Actual and predicted must be the same size");
        }
        if (actual.isEmpty()) {
            throw new IllegalArgumentException("Empty input lists");
        }

        double mean = 0.0;
        for (double v : actual) mean += v;
        mean /= actual.size();

        double numerator = 0;
        double denominator = 0;

        for (int i = 0; i < actual.size(); i++) {
            numerator += Math.pow(predicted.get(i) - actual.get(i), 2);
            denominator += Math.pow(actual.get(i) - mean, 2);
        }

        if (denominator == 0.0) return 1.0;

        return 1.0 - numerator / denominator;
    }
}
