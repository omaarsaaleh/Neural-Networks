package com.nn;

import com.nn.functions.loss.LossFunction;
import com.nn.functions.loss.MeanSquaredError;
import com.nn.optimizers.Optimizer;

import java.util.ArrayList;
import java.util.List;

public class NeuralNetwork {
    private final List<Layer> layers;

    public NeuralNetwork() {
        this.layers = new ArrayList<>();
    }

    public NeuralNetwork(List<Layer> layers) {
        this.layers = layers;
    }

    public void addLayer(Layer layer) {
        layers.add(layer);
    }

    public void setOptimizer(Optimizer optimizer) {
        for (Layer layer : layers) {
            layer.setOptimizer(optimizer);
        }
    }

    public List<Double> predict(List<Double> input) {
        List<Double> output = input;
        for (Layer layer : layers) {
            output = layer.forward(output);
        }
        return output;
    }

    public void fit(List<List<Double>> x, List<List<Double>> y, double learningRate, int epochs, int batchSize, LossFunction lossFunction, boolean verbose) {
        for (int epoch = 0; epoch < epochs; epoch++) {
            double epochLoss = 0.0;

            for (int batchStart = 0; batchStart < x.size(); batchStart += batchSize) {
                int batchEnd = Math.min(batchStart + batchSize, x.size());

                for (int i = batchStart; i < batchEnd; i++) {
                    List<Double> output = predict(x.get(i));
                    List<Double> error = lossFunction.derivative(y.get(i), output);
                    epochLoss += lossFunction.apply(y.get(i), output);

                    for (int k = layers.size() - 1; k >= 0; k--) {
                        Layer layer = layers.get(k);
                        error = layer.accumulateGradients(error);
                    }
                }

                for (Layer layer : layers) {
                    layer.applyGradients(learningRate);
                }
            }

            if (verbose && epoch % 100 == 0) {
                double avgLoss = epochLoss / x.size();
                System.out.println("Epoch " + (epoch + 1) + " - Loss: " + avgLoss);
            }
        }
    }

    public void fit(List<List<Double>> x, List<List<Double>> y, double learningRate, int epochs, int batchSize, LossFunction lossFunction, Optimizer optimizer, boolean verbose) {
        setOptimizer(optimizer);
        fit(x, y, learningRate, epochs, batchSize, lossFunction, verbose);
    }

    public void fit(List<List<Double>> x, List<List<Double>> y, double learningRate, int epochs, int batchSize, LossFunction lossFunction) {
        fit(x, y, learningRate, epochs, batchSize, lossFunction, false);
    }

    public void fit(List<List<Double>> x, List<List<Double>> y, double learningRate, int epochs, int batchSize) {
        fit(x, y, learningRate, epochs, batchSize, new MeanSquaredError(), false);
    }
    
    public void fit(List<List<Double>> x, List<List<Double>> y, double learningRate, int epochs) {
        fit(x, y, learningRate, epochs, 1, new MeanSquaredError(), false);
    }
}