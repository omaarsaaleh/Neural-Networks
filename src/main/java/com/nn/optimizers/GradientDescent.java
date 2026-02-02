package com.nn.optimizers;

import java.util.List;

public class GradientDescent implements Optimizer {

    public void updateWeights(List<List<Double>> parameters, List<List<Double>> gradients, double learningRate, int batchSize) {
        for (int i = 0; i < parameters.size(); i++) {
            List<Double> paramRow = parameters.get(i);
            List<Double> gradRow = gradients.get(i);
            for (int j = 0; j < paramRow.size(); j++) {
                paramRow.set(j, paramRow.get(j) - learningRate * gradRow.get(j) / batchSize);
                gradRow.set(j, 0.0);
            }
        }
    }

    @Override
    public void updateBias(List<Double> parameters, List<Double> gradients, double learningRate, int batchSize) {
        for (int i = 0; i < parameters.size(); i++) {
            parameters.set(i, parameters.get(i) - learningRate * gradients.get(i) / batchSize);
            gradients.set(i, 0.0);
        }
    }

    @Override
    public Optimizer copy() {
        return new GradientDescent();
    }
}
