# This file will design a simple feedforward neural network using PyTorch.
# But will only fill in the skeleton of the code one line at time, and explain each line as we go.

import torch
import torch.nn as nn
# We import the necessary libraries. torch is the main PyTorch library, and torch.nn contains the building blocks for neural networks.

class SimpleNN(nn.Module):
    # This function definition incluides nn.Module, because 
    # we want to create a custom neural network by inheriting from the nn.Module class.
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNN, self).__init__()

        # Is this the input layer?
        # 
        # nn.Linear = fully connected layer, which applies a linear transformation to the incoming data: y = xA^T + b
        self.fc1 = nn.Linear(input_size, hidden_size)

        # ReLU is the activation function to apply non-linearity
        self.relu = nn.ReLU()
       
        # Another fully connected layer takes input from the input 
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # This is the forward pass of the network, where we define how the input data flows through the layers.
        out = self.fc1(x)  # Pass the input through the first fully connected layer
        out = self.relu(out)  # Apply ReLU activation function
        out = self.fc2(out)  # Pass the result through the second fully connected layer
        return out  # Return the output of the network
    
    def predict(self, x):
        nn_output = self.forward(x)  # Get the output from the forward pass
        _, predicted = torch.softmax(nn_output.data, 1).max(1)
        # torch.softmax converts the output to probabilities, and .max(1) gets the index of the highest probability, which is the predicted class.
        return predicted
        # Use Softmax when want probabilities
        # Use max when want the predicted class index

    def loss(self, output, target):
        # This function calculates the loss between the predicted output and the target labels.
        criterion = nn.CrossEntropyLoss()  # We use CrossEntropyLoss for classification tasks
        return criterion(output, target)  # Return the computed loss
    
# Example usage:
# input_size = 10, hidden_size = 5, output_size = 3
# model = SimpleNN(input_size, hidden_size, output_size)
# This creates an instance of the SimpleNN class with specified input, hidden, and output sizes

# Do I need a backward function?
# No, you do not need to define a backward function in PyTorch. The autograd system automatically computes the gradients for you when you call loss.backward(). You just need to define the forward pass and the loss function, and PyTorch will handle the backward pass for you.

def main():
    # This is the main function where we will create an instance of the SimpleNN class and test it
    input_size = 10
    hidden_size = 5
    output_size = 3
    model = SimpleNN(input_size, hidden_size, output_size)
    # Create a random input tensor with the shape (1, input_size)
    input_tensor = torch.randn(1, input_size)
    # Get the output from the model
    output = model(input_tensor)
    print("Output:", output)
    # Example target tensor for loss calculation (assuming we have 3 classes)
    target = torch.tensor([1])  # Target class index
    loss = model.loss(output, target)
    print("Loss:", loss.item())
    
if __name__ == "__main__":
    main()