package com.nn.preprocessing.scale;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public class StandardScaler extends Scaler {

    private List<Double> mean;
    private List<Double> std;

    @Override
    public void fit(List<List<Double>> data) {
        if (data.isEmpty()) return;
        int rows = data.size();
        int cols = data.getFirst().size();

        mean = new ArrayList<>(Collections.nCopies(cols, 0.0));
        std = new ArrayList<>(Collections.nCopies(cols, 0.0));

        for (List<Double> row : data) {
            for (int j = 0; j < cols; j++) {
                mean.set(j, mean.get(j) + row.get(j));
            }
        }
        for (int j = 0; j < cols; j++) {
            mean.set(j, mean.get(j) / rows);
        }

        for (List<Double> row : data) {
            for (int j = 0; j < cols; j++) {
                std.set(j, std.get(j) + Math.pow(row.get(j) - mean.get(j), 2));
            }
        }
        for (int j = 0; j < cols; j++) {
            std.set(j, Math.sqrt(std.get(j) / rows));
        }
    }

    @Override
    public List<List<Double>> transform(List<List<Double>> data) {
        if (data.isEmpty()) return new ArrayList<>();
        int rows = data.size();
        int cols = data.getFirst().size();
        List<List<Double>> scaled = new ArrayList<>(rows);

        for (int i = 0; i < rows; i++) {
            List<Double> scaledRow = new ArrayList<>(cols);
            for (int j = 0; j < cols; j++) {
                if (std.get(j) == 0.0) {
                    scaledRow.add(0.0);
                }
                else {
                    scaledRow.add((data.get(i).get(j) - mean.get(j)) / std.get(j));
                }
            }
            scaled.add(scaledRow);
        }
        return scaled;
    }
}
