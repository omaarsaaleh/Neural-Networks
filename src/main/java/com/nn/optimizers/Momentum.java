package com.nn.optimizers;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public class Momentum implements Optimizer {
    private final double beta;
    private List<List<Double>> weightVelocities;
    private List<Double> biasVelocities;

    public Momentum(double beta) {
        this.beta = beta;
    }

    @Override
    public void updateWeights(List<List<Double>> parameters, List<List<Double>> gradients, double learningRate, int batchSize) {
        if (weightVelocities == null) {
            weightVelocities = new ArrayList<>(parameters.size());
            for (List<Double> row : parameters) {
                weightVelocities.add(new ArrayList<>(Collections.nCopies(row.size(), 0.0)));
            }
        }

        for (int i = 0; i < parameters.size(); i++) {
            List<Double> paramRow = parameters.get(i);
            List<Double> gradRow = gradients.get(i);
            List<Double> velRow = weightVelocities.get(i);
            
            for (int j = 0; j < paramRow.size(); j++) {
                double val = beta * velRow.get(j) + (1 - beta) * gradRow.get(j);
                velRow.set(j, val);
                paramRow.set(j, paramRow.get(j) - learningRate * val / batchSize);
                gradRow.set(j, 0.0);
            }
        }
    }

    @Override
    public void updateBias(List<Double> parameters, List<Double> gradients, double learningRate, int batchSize) {
        if (biasVelocities == null) {
            biasVelocities = new ArrayList<>(Collections.nCopies(parameters.size(), 0.0));
        }

        for (int i = 0; i < parameters.size(); i++) {
            double val = beta * biasVelocities.get(i) + (1 - beta) * gradients.get(i);
            biasVelocities.set(i, val);
            parameters.set(i, parameters.get(i) - learningRate * val / batchSize);
            gradients.set(i, 0.0);
        }
    }

    @Override
    public Optimizer copy() {
        return new Momentum(this.beta);
    }
}
