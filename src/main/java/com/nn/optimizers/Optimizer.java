package com.nn.optimizers;

import java.util.List;

public interface Optimizer {
    void updateWeights(List<List<Double>> parameters, List<List<Double>> gradients, double learningRate, int batchSize);
    void updateBias(List<Double> parameters, List<Double> gradients, double learningRate, int batchSize);
    Optimizer copy();
}
