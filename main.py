import numpy as np
from src.data import *
from src.train import train_model


X_train, y_train, X_test, y_test=load_data()

X_train=normalize_data(X_train)
X_test=normalize_data(X_test)

X_train=reshape_data(X_train)
X_test=reshape_data(X_test)

X_train, y_train, X_val, y_val= split_data(X_train, y_train)

y_train=one_hot(y_train,10)
y_val=one_hot(y_val,10)
y_test=one_hot(y_test,10)

gamma=0.9
beta=0.9
beta1 = 0.9
beta2 = 0.999
epsilon = 1e-8
epochs=25
batch_size=64
hidden_layers=3
neurons=[512, 256, 128]
Initialization='He' 
activation='ReLU' 
optimizer='adam' 
learning_rate=1e-3


results=train_model(X_train, y_train, X_val, y_val, X_test, y_test, epochs, batch_size, hidden_layers, neurons, 
                Initialization, activation, optimizer, learning_rate, 
                gamma, beta, beta1, beta2, epsilon)

trained_weights=results['weights']
trained_biases=results['biases']

train_accuracies=results['train_accuracies']
validation_accuracies=results['validation_accuracies']
test_accuracy=results['test_accuracy']

training_losses=results['training_losses']
validation_losses=results['validation_losses']
test_loss=results['test_loss']

y_pred_train=results['y_pred_train']
y_pred_val=results['y_pred_val']
y_pred_test=results['y_pred_test']


print(train_accuracies[-1])
print(training_losses[-1])
print(validation_accuracies[-1])
print(validation_losses[-1])
print(test_accuracy)
print(test_loss)