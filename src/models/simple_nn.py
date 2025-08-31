import numpy as np
from src.utils.activations import sigmoid, sigmoid_derivative

class SimpleNeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        np.random.seed(42)
        self.weight_input_hidden = np.random.rand(input_size, hidden_size)
        self.weight_hidden_output = np.random.rand(hidden_size, output_size)
        self.bias_hidden = np.random.rand(1, hidden_size)
        self.bias_output = np.random.rand(1, output_size)
        
    def forward(self, X):
        self.hidden_input = np.dot(X, self.weight_input_hidden) + self.bias_hidden
        self.hidden_output = sigmoid(self.hidden_input)
        self.final_input = np.dot(self.hidden_output, self.weight_hidden_output) + self.bias_output
        self.final_output = sigmoid(self.final_input)
        return self.final_output
    
    def backward(self, X, y, lr = 0.1):
        err = y - self.final_output
        
        d_output = err * sigmoid_derivative(self.final_output)
        d_hidden = d_output.dot(self.weight_hidden_output.T) * sigmoid_derivative(self.hidden_output)
        
        self.weight_hidden_output += self.hidden_output.T.dot(d_output) * lr
        self.weight_input_hidden += X.T.dot(d_hidden) * lr
        self.bias_output += np.sum(d_output, axis = 0, keepdims = True) * lr
        self.bias_hidden += np.sum(d_hidden, axis = 0, keepdims = True) * lr
