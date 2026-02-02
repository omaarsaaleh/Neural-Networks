package com.nn;

import com.nn.functions.activation.ActivationFunction;
import com.nn.functions.weight.WeightInitializer;
import com.nn.optimizers.GradientDescent;
import com.nn.optimizers.Optimizer;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public class Layer {
    private final ActivationFunction activationFunction;
    private final int thisSize;
    private final int nextSize;
    private final List<List<Double>> weights;
    private final List<Double> bias;

    private List<Double> lastInput;
    private final List<Double> lastZ;
    
    private int batchSize = 0;
    private final List<List<Double>> weightGradients;
    private final List<Double> biasGradients;

    private Optimizer optimizer;

    public Layer(int thisSize, int nextSize, WeightInitializer weightInitializer, ActivationFunction activationFunction) {
        this.thisSize = thisSize;
        this.nextSize = nextSize;
        this.weights = weightInitializer.initialize(thisSize, nextSize);
        this.bias = new ArrayList<>(Collections.nCopies(nextSize, 0.0));
        this.lastZ = new ArrayList<>(Collections.nCopies(nextSize, 0.0));
        this.activationFunction = activationFunction;
        this.weightGradients = new ArrayList<>(thisSize);
        for (int i = 0; i < thisSize; i++) {
            this.weightGradients.add(new ArrayList<>(Collections.nCopies(nextSize, 0.0)));
        }
        this.biasGradients = new ArrayList<>(Collections.nCopies(nextSize, 0.0));
        this.optimizer = new GradientDescent();
    }
    
    public void setOptimizer(Optimizer optimizer) {
        this.optimizer = optimizer.copy();
    }

    public List<Double> forward(List<Double> input) {
        this.lastInput = input;
        List<Double> output = new ArrayList<>(nextSize);
        
        for (int i = 0; i < nextSize; i++) {
            double sum = bias.get(i);
            for (int j = 0; j < thisSize; j++) {
                sum += weights.get(j).get(i) * input.get(j);
            }
            double val = activationFunction.apply(sum);
            output.add(val);
            lastZ.set(i, sum);
        }
        
        return output;
    }

    public List<Double> backward(List<Double> error, double learningRate) {
        List<Double> nextError = this.accumulateGradients(error);
        this.applyGradients(learningRate);
        return nextError;
    }

    public List<Double> accumulateGradients(List<Double> error) {
        List<Double> nextError = new ArrayList<>(Collections.nCopies(thisSize, 0.0));
        this.batchSize++;
        
        for (int i = 0; i < nextSize; i++) {
            double delta = error.get(i) * activationFunction.derivative(lastZ.get(i));
            biasGradients.set(i, biasGradients.get(i) + delta);
            
            for (int j = 0; j < thisSize; j++) {
                double oldWeight = weights.get(j).get(i);
                nextError.set(j, nextError.get(j) + oldWeight * delta);
                
                double currentGrad = weightGradients.get(j).get(i);
                weightGradients.get(j).set(i, currentGrad + delta * lastInput.get(j));
            }
        }
        
        return nextError;
    }

    public void applyGradients(double learningRate) {
        optimizer.updateBias(bias, biasGradients, learningRate, batchSize);
        optimizer.updateWeights(weights, weightGradients, learningRate, batchSize);
        this.batchSize = 0;
    }
}
