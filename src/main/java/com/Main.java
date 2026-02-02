package com;

import com.nn.NeuralNetwork;
import com.nn.NeuralNetworkBuilder;
import com.nn.functions.activation.Linear;
import com.nn.functions.activation.Sigmoid;
import com.nn.functions.loss.MeanSquaredError;
import com.nn.functions.weight.RandomUniformInitializer;
import com.nn.optimizers.GradientDescent;
import com.nn.preprocessing.DataSplitter;
import com.nn.preprocessing.missing.MeanImputation;
import com.nn.preprocessing.missing.MissingValuesHandler;
import com.nn.preprocessing.scale.MinMaxScaler;
import com.nn.preprocessing.scale.Scaler;
import com.nn.scoring.R2Scorer;
import com.nn.scoring.Scorer;

import java.io.*;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

public class Main {
    public static void main(String[] args) {
        List<List<List<Double>>> data = readData("Cellphone.csv");
        List<List<Double>> X = data.get(0);
        List<List<Double>> Y = data.get(1);

        System.out.println("Preprocessing");

        System.out.println("Replacing missing values with mean");
        MissingValuesHandler missingValuesHandler = new MeanImputation();
        X = missingValuesHandler.handle(X);

        System.out.println("Scaling input to range [0, 1]");
        Scaler scaler = new MinMaxScaler();
        X = scaler.fitTransform(X);

        System.out.println("Splitting data into train and test sets");
        DataSplitter.SplitResult split =
                DataSplitter.trainTestSplit(X, Y, 0.8, 42);

        NeuralNetwork nn = new NeuralNetworkBuilder()
                .setInputSize(12)
                .setWeightInitializer(
                        new RandomUniformInitializer(-0.5, 0.5, 42))
                .setOptimizer(new GradientDescent())
                .addLayer(24, new Sigmoid())
                .addLayer(12, new Sigmoid())
                .addLayer(1, new Linear())
                .build();

        int epochs = 1000;
        double learningRate = 0.00001;

        System.out.println("\nTraining");
        nn.fit(split.trainX, split.trainY,
                learningRate, epochs, 1,
                new MeanSquaredError(), true);

        List<Double> actual = new ArrayList<>();
        List<Double> predicted = new ArrayList<>();

        System.out.println("\nTesting");

        for (int i = 0; i < split.testX.size(); i++) {
            List<Double> input = split.testX.get(i);
            double expected = split.testY.get(i).getFirst();
            double pred = nn.predict(input).getFirst();

            actual.add(expected);
            predicted.add(pred);

            System.out.println("Expected: " + expected +
                    ", Predicted: " + pred);
        }

        Scorer scorer = new R2Scorer();
        System.out.println("\nR2 Score: " +
                scorer.apply(actual, predicted));

    }

    public static List<List<List<Double>>> readData(String filePath) {
        List<List<Double>> xList = new ArrayList<>();
        List<List<Double>> yList = new ArrayList<>();

        InputStream is = Main.class
                .getClassLoader()
                .getResourceAsStream(filePath);

        try (BufferedReader br = new BufferedReader(new InputStreamReader(is) )) {

            String line;
            boolean firstLine = true;

            while ((line = br.readLine()) != null) {
                if (firstLine) {
                    firstLine = false;
                    continue;
                }

                String[] values = line.split(",");
                List<Double> features = new ArrayList<>();

                for (int i = 2; i < values.length; i++) {
                    try {
                        features.add(Double.parseDouble(values[i]));
                    }
                    catch (NumberFormatException e) {
                        features.add(null);
                    }
                }

                xList.add(features);
                yList.add(
                        new ArrayList<>(
                                List.of(Double.parseDouble(values[1]))));
            }

        } catch (IOException e) {
            e.printStackTrace();
            return null;
        }

        List<List<List<Double>>> result = new ArrayList<>();
        result.add(xList);
        result.add(yList);
        return result;
    }
}