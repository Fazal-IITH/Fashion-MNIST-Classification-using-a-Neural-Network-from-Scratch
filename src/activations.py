import numpy as np

def cal_sigmoid(x):
    return 1 / (1 + np.exp(-x))

def cal_identity(x):
    return x

def cal_tanh(x):
    return np.tanh(x)

def cal_ReLU(x):
    return np.maximum(0, x)

def cal_softmax(x):
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=0, keepdims=True)


#Derivates of activation functions

def sigmoid_derv(sigmoid_x):
    return sigmoid_x*(1-sigmoid_x)

def identity_derv(identity_x):
    return np.ones(identity_x.shape)

def tanh_derv(tanh_x):
    return 1-((tanh_x)**2)

def ReLU_derv(ReLU_x):
    indices=np.where(ReLU_x==0) #Output 2 arrays -> row array, column array
    ans=np.ones(ReLU_x.shape)
    ans[indices[0],indices[1]]=0
    return ans
    #Or we can do return ReLU_x>0