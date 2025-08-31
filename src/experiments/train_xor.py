import numpy as np
from src.models.simple_nn import SimpleNeuralNetwork




def TrainXOR():
    X = np.array([[0,0],[0,1],[1,0],[1,1]]) 
    y = np.array([[0],[1],[1],[0]])
    
    nn = SimpleNeuralNetwork(input_size = 2, hidden_size = 2, output_size = 1)
    
    
    
    for epoch in range(10000):
        output = nn.forward(X)
        nn.backward(X, y, lr = 0.2)
        
        if epoch % 2000 == 0:
            loss = np.mean((y - output) ** 2)
            print(f"Epoch {epoch}, Loss: {loss}")
            
    print("\nFinal predictions:")
    print(output)
