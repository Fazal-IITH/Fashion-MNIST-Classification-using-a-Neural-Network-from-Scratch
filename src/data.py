import numpy as np
from keras.datasets import fashion_mnist

#Data Loading

def load_data():
    (X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
    return X_train, y_train, X_test, y_test


#Normalize the data
def normalize_data(X):
    return X/255.0


#Reshape Images(Original Shape->(60000, 28, 28))
def reshape_data(X):
    return X.reshape(X.shape[0],-1).T


#One-Hot Encoding for Labels
def one_hot(y,num_classes=10):
    y = y.reshape(1, -1) #bcoz y is of the form (60000,)
    one_hot_y=np.zeros((num_classes,y.shape[1]))
    one_hot_y[y.flatten(),np.arange(y.shape[1])]=1
    return one_hot_y

#Train-Validation Split
def split_data(X_train, y_train):

    #10 percent of X_train is kept aside for Validation set
    indices=np.random.permutation(X_train.shape[-1])
    indices=indices[:int(X_train.shape[-1]/10)]
    X_val=X_train[:,indices]
    X_train= np.delete(X_train, indices, axis=1)

    y_train=y_train.reshape(y_train.shape[0],-1)
    y_train=y_train.T

    y_val= y_train[:,indices]
    y_train= np.delete(y_train, indices, axis=1)

    return X_train, y_train, X_val, y_val


#Batches Creation
def create_batches(input_X, input_Y, batch_size=4):
    #input_X is of format (Features x Example)-(nxm) bcoz we are doing (z = WX + b) not (z = XW + b)
    m=input_X.shape[-1]

    #Why not index=np.random.randint(0,m,size=m), bcoz of sampling with replacements
    indices = np.random.permutation(m)

    batches_X=[]
    batches_Y=[]
    #Why not use floor? bcoz some examples will left out in case (m%batch_size)!=0 and then i have to take them into account
    #after for loop.
    for i in range(0,m,batch_size):
        columns=indices[i:i+batch_size]
        batches_X.append(input_X[:,columns])
        batches_Y.append(input_Y[:,columns])

    return batches_X, batches_Y


