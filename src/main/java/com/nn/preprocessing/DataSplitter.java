package com.nn.preprocessing;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

public class DataSplitter {
    public static SplitResult trainTestSplit(List<List<Double>> X, List<List<Double>> Y, double trainRatio, Random random) {
        if (X.size() != Y.size())
            throw new IllegalArgumentException("Input and Output must have same number of rows");

        if (trainRatio <= 0 || trainRatio >= 1)
            throw new IllegalArgumentException("Train ratio must be in range (0, 1)");

        int n = X.size();
        int trainSize = (int) Math.round(n * trainRatio);
        
        List<Integer> indices = new ArrayList<>(n);
        for (int i = 0; i < n; i++) indices.add(i);
        Collections.shuffle(indices, random);

        List<List<Double>> trainX = new ArrayList<>();
        List<List<Double>> trainY = new ArrayList<>();
        List<List<Double>> testX  = new ArrayList<>();
        List<List<Double>> testY  = new ArrayList<>();

        for (int i = 0; i < n; i++) {
            int idx = indices.get(i);
            if (i < trainSize) {
                trainX.add(X.get(idx));
                trainY.add(Y.get(idx));
            }
            else {
                testX.add(X.get(idx));
                testY.add(Y.get(idx));
            }
        }

        return new SplitResult(trainX, trainY, testX, testY);
    }

    public static SplitResult trainTestSplit(List<List<Double>> X, List<List<Double>> Y, double trainRatio) {
        return trainTestSplit(X, Y, trainRatio, new Random());
    }
    public static SplitResult trainTestSplit(List<List<Double>> X, List<List<Double>> Y) {
        return trainTestSplit(X, Y, 0.8, new Random());
    }
    public static SplitResult trainTestSplit(List<List<Double>> X, List<List<Double>> Y, double trainRatio, int seed) {
        return trainTestSplit(X, Y, trainRatio, new Random(seed));
    }
    
    public static final class SplitResult {
        public final List<List<Double>> trainX;
        public final List<List<Double>> trainY;
        public final List<List<Double>> testX;
        public final List<List<Double>> testY;

        private SplitResult(
                List<List<Double>> trainX,
                List<List<Double>> trainY,
                List<List<Double>> testX,
                List<List<Double>> testY
        ) {
            this.trainX = trainX;
            this.trainY = trainY;
            this.testX = testX;
            this.testY = testY;
        }
    }
}
