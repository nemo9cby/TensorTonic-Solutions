import numpy as np

def sigmoid(x):
    """
    Vectorized sigmoid function.
    """
    # Write code here
    rho = 1 / (1 + np.exp(-np.array(x)))
    
    return rho