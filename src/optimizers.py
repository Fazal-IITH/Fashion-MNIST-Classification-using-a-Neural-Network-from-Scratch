import numpy as np

    
#Stochastic Gradient Descent

def sgd(weights, biases, grad_weights, grad_biases, learning_rate):

    num_layers = len(weights)

    for i in range(num_layers):
        weights[i] -= learning_rate * grad_weights[i]
        biases[i] -= learning_rate * grad_biases[i]

    return weights, biases

#Momentum based Gradient Descent

def momentum(weights, biases, grad_weights, grad_biases, velocity_W, velocity_b, 
             learning_rate, gamma):

    num_layers = len(weights)

    for i in range(num_layers):
        velocity_W[i] = (gamma * velocity_W[i]) + (learning_rate * grad_weights[i])
        weights[i] -= velocity_W[i]

        velocity_b[i] = (gamma * velocity_b[i]) + (learning_rate * grad_biases[i])
        biases[i] -= velocity_b[i]

    return weights,biases,velocity_W,velocity_b

#RMSProp

def rmsprop(weights, biases, grad_weights, grad_biases, square_W, square_b, 
            learning_rate, beta, epsilon=1e-8):

    num_layers = len(weights)

    for i in range(num_layers):

        square_W[i] = (beta*square_W[i]) + ((1 - beta)*np.square(grad_weights[i]))
        weights[i] -= (learning_rate*grad_weights[i])/(np.sqrt(square_W[i]) + epsilon)

        square_b[i] = (beta*square_b[i]) + ((1 - beta)*np.square(grad_biases[i]))
        biases[i] -= (learning_rate*grad_biases[i])/(np.sqrt(square_b[i]) + epsilon)

    return weights, biases, square_W, square_b

#Adam Optimizer

def adam(weights, biases, grad_weights, grad_biases, velocity_W, velocity_b, square_W, square_b,
         learning_rate, beta1=0.9, beta2=0.999, epsilon=1e-8, timestep=1):

    num_layers = len(weights)

    for i in range(num_layers):

        # First Moment
        velocity_W[i] = (beta1*velocity_W[i]) + ((1 - beta1)*grad_weights[i])
        velocity_b[i] = (beta1*velocity_b[i]) + ((1 - beta1)*grad_biases[i])

        # Second Moment
        square_W[i] = (beta2*square_W[i]) + ((1 - beta2)*np.square(grad_weights[i]))
        square_b[i] = (beta2*square_b[i]) + ((1 - beta2)*np.square(grad_biases[i]))

        # Bias Correction
        velocity_W_hat = (velocity_W[i]/(1 - (beta1 ** timestep)))
        velocity_b_hat = (velocity_b[i]/(1 - (beta1 ** timestep)))

        square_W_hat = (square_W[i]/(1 - (beta2 ** timestep)))
        square_b_hat = (square_b[i]/(1 - (beta2 ** timestep)))

        weights[i] -= (learning_rate*velocity_W_hat)/(np.sqrt(square_W_hat) + epsilon)
        biases[i] -= (learning_rate*velocity_b_hat)/(np.sqrt(square_b_hat) + epsilon)

    return weights, biases, velocity_W, velocity_b, square_W, square_b

#NAG Gradient Descent

def nag(weights, biases, grad_weights, grad_biases, velocity_W, velocity_b, 
        learning_rate, gamma):

    num_layers = len(weights)

    for i in range(num_layers):
        velocity_W[i] = (gamma * velocity_W[i]) + (learning_rate * grad_weights[i])
        weights[i] -= velocity_W[i]

        velocity_b[i] = (gamma * velocity_b[i]) + (learning_rate * grad_biases[i])
        biases[i] -= velocity_b[i]

    return weights,biases,velocity_W,velocity_b
