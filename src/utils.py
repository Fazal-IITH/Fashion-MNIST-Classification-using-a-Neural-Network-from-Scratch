import numpy as np

#Accuracy Calculation

def cal_accuracy(y_actual, y_pred):
    #Why argmax instead of max? bcoz my y_pred and y_actual is in one -hot vector form, so the indices should match
    #No need for threshold as the max value index will be chosen as predicted class
    predicted_labels=np.argmax(y_pred,axis=0)
    true_labels=np.argmax(y_actual,axis=0)

    accuracy = np.mean(predicted_labels == true_labels)

    return accuracy*100


#Gradient Clipping

def gradient_clipping(grad_weights, grad_biases):

    for index in range(len(grad_weights)):
        grad_weights[index]=np.clip(grad_weights[index], -5, 5)
        grad_biases[index]= np.clip(grad_biases[index], -5, 5)

    return grad_weights, grad_biases

