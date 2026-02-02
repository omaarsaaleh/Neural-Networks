package com.nn.functions.weight;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public class RandomUniformInitializer implements WeightInitializer {
    private final Random rand;
    private final double min, max;

    public RandomUniformInitializer() {
        this.min = 0;
        this.max = 1;
        this.rand = new Random();
    }

    public RandomUniformInitializer(double min, double max) {
        this.min = min;
        this.max = max;
        this.rand = new Random();
    }

    public RandomUniformInitializer(double min, double max, int seed) {
        this.min = min;
        this.max = max;
        this.rand = new Random(seed);
    }

    @Override
    public List<List<Double>> initialize(int rows, int cols) {
        List<List<Double>> weights = new ArrayList<>(rows);
        for (int i = 0; i < rows; i++) {
            List<Double> row = new ArrayList<>(cols);
            for (int j = 0; j < cols; j++) {
                row.add(rand.nextDouble() * (max - min) + min);
            }
            weights.add(row);
        }
        return weights;
    }
}