package com.nn.functions.weight;

import java.util.List;

public interface WeightInitializer {
    List<List<Double>> initialize(int rows, int cols);
}
