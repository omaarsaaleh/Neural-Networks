package com.nn.preprocessing.scale;

import java.util.List;

public abstract class Scaler {

    public abstract void fit(List<List<Double>> data);

    public abstract List<List<Double>> transform(List<List<Double>> data);

    public List<List<Double>> fitTransform(List<List<Double>> data) {
        fit(data);
        return transform(data);
    }
}
