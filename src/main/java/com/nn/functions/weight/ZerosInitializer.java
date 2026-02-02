package com.nn.functions.weight;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public class ZerosInitializer implements WeightInitializer {
    @Override
    public List<List<Double>> initialize(int rows, int cols) {
        List<List<Double>> weights = new ArrayList<>(rows);
        for (int i = 0; i < rows; i++) {
            List<Double> row = new ArrayList<>(Collections.nCopies(cols, 0.0));
            weights.add(row);
        }
        return weights;
    }
}
