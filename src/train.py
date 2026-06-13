import numpy as np
from src.data import create_batches
from src.model import NN_Architecture, forward_propagation, compute_backprop, compute_loss
from src.optimizers import *
from src.utils import  gradient_clipping, cal_accuracy


def train_model(X_train, y_train, X_val, y_val, X_test, y_test, epochs, batch_size, hidden_layers, neurons, 
                Initialization, activation, optimizer, learning_rate, 
                gamma=0.5, beta=0.5, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8):

    train_accuracies=np.array([])
    validation_accuracies=np.array([])
    training_losses=np.array([])
    validation_losses=np.array([])
    
    num_features=X_train.shape[0]

    weights, biases=NN_Architecture(num_features,hidden_layers,neurons,Initialization)

    #Initialization(before i put this loop inside epoch loop but later realized 
    # momentum optimizers require history across epochs)
    velocity_W=[]
    velocity_b=[]
    square_W=[]
    square_b=[]

    for a in range(len(weights)):
        velocity_W.append(np.zeros(weights[a].shape))
        velocity_b.append(np.zeros(biases[a].shape))
        square_W.append(np.zeros(weights[a].shape))
        square_b.append(np.zeros(biases[a].shape))


    for epoch in range(epochs):

        batches_X, batches_Y=create_batches(X_train, y_train, batch_size)
        num_batches=len(batches_X)
        loss=0

        for i in range(num_batches):

            input_X=batches_X[i]
            y_actual=batches_Y[i]

            if optimizer=='nag':

                look_ahead_W=[]
                look_ahead_b=[]

                for j in range(len(weights)):
                    look_ahead_W.append(weights[j] - gamma * velocity_W[j])
                    look_ahead_b.append(biases[j] - gamma * velocity_b[j])

                linear_part, activation_part = forward_propagation(look_ahead_W, look_ahead_b, input_X, activation)

                loss+= compute_loss(y_actual,activation_part[-1])

                grad_weights, grad_biases=compute_backprop(linear_part, activation_part, look_ahead_W, input_X, y_actual, activation)

                # Gradient Clipping
                grad_weights, grad_biases=gradient_clipping(grad_weights, grad_biases)

                weights,biases,velocity_W,velocity_b= nag(weights, biases, grad_weights, grad_biases, 
                                                          velocity_W, velocity_b, learning_rate, gamma)

            else:  

                linear_part, activation_part=forward_propagation(weights,biases,input_X,activation)

                loss+= compute_loss(y_actual,activation_part[-1])

                grad_weights, grad_biases=compute_backprop(linear_part, activation_part, weights, input_X, y_actual, activation)
                
                # Gradient Clipping
                grad_weights, grad_biases=gradient_clipping(grad_weights, grad_biases)

                if optimizer == "sgd":
                    weights, biases = sgd(weights, biases, grad_weights, grad_biases, learning_rate)

                elif optimizer == "momentum":
                    weights, biases, velocity_W, velocity_b = momentum(weights, biases, grad_weights, grad_biases, 
                                                                       velocity_W, velocity_b, learning_rate, gamma)

                elif optimizer == "rmsprop":
                    weights, biases, square_W, square_b = rmsprop(weights, biases, grad_weights, grad_biases, 
                                                                  square_W, square_b, learning_rate, beta, epsilon)

                elif optimizer == "adam":
                    weights, biases, velocity_W, velocity_b, square_W, square_b = adam(weights, biases, 
                                                    grad_weights, grad_biases, velocity_W, velocity_b, square_W, square_b,
                                                     learning_rate, beta1, beta2, epsilon, i+1+(epoch * num_batches))


        _, activation_part_train=forward_propagation(weights,biases,X_train,activation)
        _, activation_part_val=forward_propagation(weights,biases,X_val,activation)

        training_loss= loss/num_batches
        val_loss = compute_loss(y_val, activation_part_val[-1])

        y_pred_train=activation_part_train[-1]
        y_pred_val=activation_part_val[-1]

        train_accuracy=cal_accuracy(y_train, y_pred_train)
        validation_accuracy=cal_accuracy(y_val, y_pred_val)

        train_accuracies=np.append(train_accuracies,train_accuracy)
        validation_accuracies=np.append(validation_accuracies,validation_accuracy)
        
        training_losses=np.append(training_losses,training_loss)
        validation_losses=np.append(validation_losses,val_loss)
    
    _, activation_part_test=forward_propagation(weights,biases,X_test,activation)
    y_pred_test=activation_part_test[-1]
    test_loss = compute_loss(y_test, activation_part_test[-1])
    test_accuracy=cal_accuracy(y_test, y_pred_test)
    
    return {
        "train_accuracies": train_accuracies,
        "validation_accuracies": validation_accuracies,
        "test_accuracy": test_accuracy,

        "training_losses": training_losses,
        "validation_losses": validation_losses,
        "test_loss": test_loss,

        "y_pred_train": y_pred_train,
        "y_pred_val": y_pred_val,
        "y_pred_test": y_pred_test,

        "weights": weights,
        "biases": biases
    }