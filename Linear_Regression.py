
import numpy as np
import Helpers
import importlib
from Helpers import Matrix
from numpy.linalg import pinv,norm,inv
import random
importlib.reload(Helpers)


class LinearRegression():
    def __init__(self, method, loss = "MSE", regularization = None, l = 0 , lr = 0.001, epochs = 100, batch_size = 100):
        self.method = method
        self.loss = loss
        self.w = None
        self.error = None
        self.epochs = epochs
        self.lr = lr
        self.grad = None
        self.loss = []
        self.ws = []
        self.batch_size = batch_size
        self.ridge= (regularization == 'ridge')*l
        np.random.seed(42)

    def fit(self,X,y):

        if self.method == 'analytical':
            print("Computing Inverse")

            X_inv = inv(X.T @ X) @ X.T

            self.w = (X_inv@y)
            self.error = (norm(y - X@self.w)**2)*(1/(2*X.shape[0]))
            return self.w, self.error
        if self.method == 'gd':
            #self.w = Matrix(np.random.randn(X.n,1).tolist())
            print("Commencing Gradient Descent")
            print("------------------------------------------------")

            self.w = np.zeros((X.shape[1],1))
            #self.w = np.random.multivariate_normal(np.zeros((X.shape[1])),np.eye(X.shape[1],X.shape[1])).reshape(-1,1)
            for epoch in range(self.epochs):
                self.error = (norm((y - X@self.w))**2)*(1/(2*X.shape[0])) + self.ridge*norm(self.w)**2
                self.loss.append(self.error)
                self.grad = ((X.T)@(X@self.w - y))*(1/X.shape[0]) + self.ridge*self.w*(1/X.shape[0])
    
                self.w -= self.grad*self.lr
                self.ws.append(self.w.copy())
                if((epoch+1)%1000 == 0):
                    print(f"epoch:[{epoch+1}/{self.epochs}]")
                    print(f"loss:{self.error}")
            return self.w,self.loss,self.ws
        if self.method == 'sgd':
            print("Commencing Stochastic Gradient Descent")
            print("------------------------------------------------")
            self.w = np.zeros((X.shape[1],1))
            for epoch in range(self.epochs):
                for batch in range(0,X.shape[1],self.batch_size):
                    X_batch = X[batch:batch+self.batch_size,:]
                    y_batch = y[batch:batch+self.batch_size,:]

                    self.error = (norm((y_batch - X_batch@self.w))**2)*(1/(2*X_batch.shape[0])) + self.ridge*norm(self.w)**2
                    self.grad = ((X_batch.T)@(X_batch@self.w - y_batch))*(1/X_batch.shape[0]) + self.ridge*self.w*(1/X.shape[0])
                    self.w -= self.grad*self.lr
                self.loss.append(self.error)
                self.ws.append(self.w.copy())
                if((epoch+1)%1000 == 0):
                    print(f"epoch:[{epoch+1}/{self.epochs}]")
                    print(f"loss:{self.error}")
            return self.w,self.loss,self.ws
    def predict(self, X, y):
        if self.w is None:
            raise Exception("Please run the fit method")
        y_preds = X@self.w
        error = (norm((y - y_preds))**2)*(1/(2*X.shape[0])) 
        return y_preds, error
        
        
        
    def cross_validate(self,X,y,K):
        indices = np.arange(X.shape[0])
        np.random.shuffle(indices)
        shuffled_X = X[indices]
        shuffled_y = y[indices]
        cv_errors = []
        for start in range(0,X.shape[0] - K,K):
            X_test = shuffled_X[start:start+K,:]
            X_train = shuffled_X[np.r_[0:max(start , 0), min(start + K, shuffled_X.shape[0]) :shuffled_X.shape[0]],:]
            y_test = shuffled_y[start:start+K,:]
            y_train = shuffled_y[np.r_[0:max(start , 0), min(start + K, shuffled_y.shape[0]) :shuffled_y.shape[0]],:]
            w_cv,_,_ = self.fit(X_train,y_train)
            _, error = self.predict(X_test,y_test)
            cv_errors.append(error)
        mean_error = np.mean(cv_errors)
        print(f"The cross-validation error for the chosen params is {mean_error}")
        return mean_error
    def compare_weights(self, w_analytical, X_test, y_test):
        if self.w is None:
            raise Exception("Please run the fit method")
        
        y_pred_ridge = X_test @ self.w
        error_ridge = (norm(y_test - y_pred_ridge)**2) * (1/(2*X_test.shape[0]))
        
        y_pred_analytical = X_test @ w_analytical
        error_analytical = (norm(y_test - y_pred_analytical)**2) * (1/(2*X_test.shape[0])) + self.ridge*norm(w_analytical)**2
        
        print(f"\nTest Error ({self.method}): {error_ridge}")
        print(f"Test Error (analytical): {error_analytical}")
        print(f"Difference: {abs(error_ridge - error_analytical)}")
        
        return error_ridge, error_analytical








            

                    






        
                




                




        


