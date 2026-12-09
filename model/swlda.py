from .stepwise import stepwisefit
import numpy as np

class Swlda():
    def __init__(self, penter = 0.05, premove = 0.1, maxiter = 64) -> None:
        self.model_name = 'swLDA'
        self.penter, self.premove, self.maxiter = penter, premove, maxiter
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
       # self.n_flash, self.nchannel, self.nT = X_train.shape
        self.b, self.se, self.pval, self.inmodel, self.stats, self.nextstep, self.history = stepwisefit(
            X_train, 
            y_train, 
            penter = self.penter, 
            premove = self.premove, 
            maxiter = self.maxiter)
        self.b = self.b.flatten()
    
    @property
    # weights
    def w(self):
        return (self.b * self.inmodel)
    
    @property
    # intercept
    def c(self):
        return self.stats['intercept']
    
    def predict_proba(self, newX: np.ndarray):
        scores = newX @ self.w + self.c
        return scores