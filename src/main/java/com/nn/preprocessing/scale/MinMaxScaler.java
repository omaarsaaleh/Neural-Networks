package com.nn.preprocessing.scale;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public class MinMaxScaler extends Scaler {

    private final double minRange;
    private final double maxRange;

    private List<Double> colMin;
    private List<Double> colMax;

    public MinMaxScaler() {
        this.minRange = 0;
        this.maxRange = 1;
    }

    public MinMaxScaler(double minRange, double maxRange) {
        this.minRange = minRange;
        this.maxRange = maxRange;
    }

    @Override
    public void fit(List<List<Double>> data) {
        if (data.isEmpty()) return;
        int cols = data.get(0).size();
        colMin = new ArrayList<>(Collections.nCopies(cols, Double.POSITIVE_INFINITY));
        colMax = new ArrayList<>(Collections.nCopies(cols, Double.NEGATIVE_INFINITY));

        for (int j = 0; j < cols; j++) {
            for (List<Double> row : data) {
                double val = row.get(j);
                colMin.set(j, Math.min(colMin.get(j), val));
                colMax.set(j, Math.max(colMax.get(j), val));
            }
        }
    }

    @Override
    public List<List<Double>> transform(List<List<Double>> data) {
        if (data.isEmpty()) return new ArrayList<>();
        int rows = data.size();
        int cols = data.get(0).size();
        List<List<Double>> scaled = new ArrayList<>(rows);

        for (int i = 0; i < rows; i++) {
            List<Double> scaledRow = new ArrayList<>(cols);
            for (int j = 0; j < cols; j++) {
                if (colMax.get(j).equals(colMin.get(j))) {
                    scaledRow.add(0.0);
                }
                else {
                    scaledRow.add((data.get(i).get(j) - colMin.get(j)) / (colMax.get(j) - colMin.get(j)) * (maxRange - minRange) + minRange);
                }
            }
            scaled.add(scaledRow);
        }
        return scaled;
    }
}
