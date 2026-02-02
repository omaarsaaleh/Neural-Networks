package com.nn.scoring;

import java.util.List;

public interface Scorer {
    double apply(List<Double> actual, List<Double> prediction);
}
