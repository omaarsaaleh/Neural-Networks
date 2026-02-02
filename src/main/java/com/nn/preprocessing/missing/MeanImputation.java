package com.nn.preprocessing.missing;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public class MeanImputation extends MissingValuesHandler {

    @Override
    public List<List<Double>> handle(List<List<Double>> data) {
        if (data.isEmpty()) return new ArrayList<>();
        int cols = data.getFirst().size();

        List<Double> sum = new ArrayList<>(Collections.nCopies(cols, 0.0));
        List<Integer> count = new ArrayList<>(Collections.nCopies(cols, 0));

        for (List<Double> row : data) {
            for (int j = 0; j < cols; j++) {
                Double v = row.get(j);
                if (!isMissing(v)) {
                    sum.set(j, sum.get(j) + v);
                    count.set(j, count.get(j) + 1);
                }
            }
        }
        
        List<Double> mean = new ArrayList<>(cols);
        for (int j = 0; j < cols; j++) {
            if (count.get(j) == 0) throw new IllegalStateException("Column " + j + " has only missing values");
            mean.add(sum.get(j) / count.get(j));
        }

        return replaceIfMissing(data, mean);
    }
}
