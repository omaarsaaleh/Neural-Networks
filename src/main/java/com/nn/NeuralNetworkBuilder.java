package com.nn;

import com.nn.functions.activation.ActivationFunction;
import com.nn.functions.weight.WeightInitializer;
import com.nn.functions.weight.XavierInitializer;
import com.nn.optimizers.GradientDescent;
import com.nn.optimizers.Optimizer;

import java.util.ArrayList;
import java.util.List;

public class NeuralNetworkBuilder {
    private int inputSize = -1;
    private final List<LayerConfig> layers = new ArrayList<>();
    private WeightInitializer weightInitializer = new XavierInitializer();
    private Optimizer optimizer = new GradientDescent();

    private static class LayerConfig {
        int size;
        ActivationFunction activation;
        
        LayerConfig(int size, ActivationFunction activation) {
            this.size = size;
            this.activation = activation;
        }
    }

    public NeuralNetworkBuilder setInputSize(int inputSize) {
        this.inputSize = inputSize;
        return this;
    }

    public NeuralNetworkBuilder addLayer(int size, ActivationFunction activation) {
        this.layers.add(new LayerConfig(size, activation));
        return this;
    }

    public NeuralNetworkBuilder setWeightInitializer(WeightInitializer weightInitializer) {
        this.weightInitializer = weightInitializer;
        return this;
    }

    public NeuralNetworkBuilder setOptimizer(Optimizer optimizer) {
        this.optimizer = optimizer;
        return this;
    }

    public NeuralNetwork build() {
        if (inputSize <= 0) {
            throw new IllegalStateException("Input size must be set.");
        }
        if (layers.isEmpty()) {
            throw new IllegalStateException("At least one layer must be added.");
        }

        NeuralNetwork nn = new NeuralNetwork();
        int currentInputSize = inputSize;

        for (LayerConfig config : layers) {
            Layer layer = new Layer(currentInputSize, config.size, weightInitializer, config.activation);
            layer.setOptimizer(optimizer);
            nn.addLayer(layer);
            currentInputSize = config.size;
        }

        return nn;
    }
}
