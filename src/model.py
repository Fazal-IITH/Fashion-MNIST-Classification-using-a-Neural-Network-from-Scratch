import numpy as np
from src.activations import *


#Neural Network Architecture

def NN_Architecture(num_features,hidden_layers=1,neurons=None,Initialization='random'):

    if neurons is None:
        neurons=[4]*hidden_layers
    else:
        neurons = neurons.copy()

    neurons.append(10)

    weights=[]
    biases=[]
    prev_features=num_features

    for i in range(len(neurons)):

        if(Initialization=='He'):
            std = np.sqrt(2 / prev_features)
            temp_weight= np.random.randn(neurons[i], prev_features) * std
            
        elif(Initialization=='Xavier'):
            limit = np.sqrt(6 / (prev_features + neurons[i]))
            temp_weight = np.random.uniform(
                -limit,
                limit,
                (neurons[i], prev_features)
            )
        else:
            temp_weight=np.random.randn(neurons[i], prev_features) * 0.01

        weights.append(temp_weight)
        biases.append(np.zeros((neurons[i],1)))
        prev_features=neurons[i]

    return weights,biases


#Forward Propagation

def forward_propagation(weights,biases,input_X,activation='sigmoid'):

    linear_part=[]
    activation_part=[]

    num_layers=len(weights)
    prev_input=input_X

    #Hidden Layers:
    for i in range(num_layers):

        #h=WX+b
        temp_linear_part=np.dot(weights[i],prev_input) + biases[i]
        linear_part.append(temp_linear_part)

        if i == num_layers-1:
            temp_activation_part= cal_softmax(temp_linear_part)
            activation_part.append(temp_activation_part)
            break

        if(activation=='identity'):
            temp_activation_part= cal_identity(temp_linear_part)
            activation_part.append(temp_activation_part)

        elif(activation=='ReLU'):
            temp_activation_part= cal_ReLU(temp_linear_part)
            activation_part.append(temp_activation_part)

        elif(activation=='tanh'):
            temp_activation_part= cal_tanh(temp_linear_part)
            activation_part.append(temp_activation_part)

        else:
            temp_activation_part= cal_sigmoid(temp_linear_part)
            activation_part.append(temp_activation_part)
        
        prev_input=activation_part[-1]

    return linear_part,activation_part

#Back Propagation

def compute_backprop(linear_part, activation_part, weights, input_X, y_actual, activation='sigmoid'):

    num_layers = len(linear_part)
    y_pred=activation_part[-1]
    m=y_actual.shape[1]

    grad_weights=[]
    grad_biases=[]

    #Grad w.r.t output layer
    grad_a_k=y_pred-y_actual

    #Loops through all the layers(Why L-1 -> 0? bcoz of indexing)
    for k in range(num_layers-1,-1,-1):

        #Grads w.r.t params
        if k == 0:
            h_prev = input_X
        else:
            h_prev = activation_part[k-1]

        # gradients(No need to sum as output is (n_k x n_k-1)
        dW = np.dot(grad_a_k, h_prev.T) / m
        #Sum across batch (n_k x m)->(n_k x 1)
        db = np.sum(grad_a_k, axis=1, keepdims=True) / m

        grad_weights.append(dW)
        grad_biases.append(db)

        #Grads w.r.t layers below
        #Why k!=0, bcoz for k=0, we dont have any previous layer
        if k > 0:

            grad_h_k_prev = np.dot(weights[k].T, grad_a_k)

            #Grads w.r.t layers below(linear_part)
            #for calculating g_dash, my functions activation_derv expect input to be activated 
            if(activation=='identity'):
                g_dash=identity_derv(cal_identity(linear_part[k-1]))
                grad_a_k_prev=grad_h_k_prev*g_dash
                
            elif(activation=='ReLU'):
                g_dash=ReLU_derv(cal_ReLU(linear_part[k-1]))
                grad_a_k_prev=grad_h_k_prev*g_dash

            elif(activation=='tanh'):
                g_dash=tanh_derv(cal_tanh(linear_part[k-1]))
                grad_a_k_prev=grad_h_k_prev*g_dash

            else:
                g_dash=sigmoid_derv(cal_sigmoid(linear_part[k-1]))
                grad_a_k_prev=grad_h_k_prev*g_dash
            grad_a_k=grad_a_k_prev
    
    grad_weights.reverse()
    grad_biases.reverse()

    return grad_weights, grad_biases

#Compute Loss

def compute_loss(y_actual,y_pred):
    m=y_actual.shape[-1]
    epsilon=1e-9
    log_y_pred=np.log(y_pred+epsilon)
    loss = (-1/m) * np.sum((y_actual * log_y_pred))
    return loss