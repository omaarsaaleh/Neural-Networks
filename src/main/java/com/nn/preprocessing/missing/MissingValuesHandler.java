package com.nn.preprocessing.missing;

import java.util.ArrayList;
import java.util.List;

public abstract class MissingValuesHandler {
    public abstract List<List<Double>> handle(List<List<Double>> data);

    protected List<List<Double>> replaceIfMissing(List<List<Double>> data, List<Double> values){
        if (data.isEmpty()) return new ArrayList<>();
        int rows = data.size(), cols = data.getFirst().size();
        List<List<Double>> result = new ArrayList<>(rows);
        
        for (List<Double> row : data) {
            List<Double> newRow = new ArrayList<>(cols);
            for (int j = 0; j < cols; j++) {
                Double v = row.get(j);
                newRow.add(isMissing(v) ? values.get(j) : v);
            }
            result.add(newRow);
        }
        return result;
    }
    public boolean isMissing(Double value){
        return value == null || Double.isNaN(value) || Double.isInfinite(value);
    }
}
