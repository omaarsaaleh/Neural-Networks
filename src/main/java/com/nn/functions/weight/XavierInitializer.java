package com.nn.functions.weight;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public class XavierInitializer implements WeightInitializer {
    private final Random rand;

    public XavierInitializer() {
        this.rand = new Random();
    }

    public XavierInitializer(int seed) {
        this.rand = new Random(seed);
    }

    @Override
    public List<List<Double>> initialize(int rows, int cols) {
        List<List<Double>> weights = new ArrayList<>(rows);
        double limit = Math.sqrt(6.0 / (rows + cols));

        for (int i = 0; i < rows; i++) {
            List<Double> row = new ArrayList<>(cols);
            for (int j = 0; j < cols; j++) {
                row.add((rand.nextDouble() * 2 * limit) - limit);
            }
            weights.add(row);
        }
        return weights;
    }
}