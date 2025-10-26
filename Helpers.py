import math
from numpy.linalg import eigh
import numpy as np


class Matrix():
    def __init__(self,_list = None, path = None):
        from numpy import ndarray,loadtxt
        if(path is not None):
            _list = loadtxt(path, delimiter = ',')

        if isinstance(_list,ndarray):
            self.matrix = _list.tolist()
        else:
            self.matrix = list(_list)
        self.m = len(self.matrix) # rows
        self.n = len(self.matrix[0]) # cols
    def __getitem__(self,args):
        if(isinstance(args,tuple)):
            raise Exception("Haven't implemented yet")
            
        else:
            return self.matrix[args]

    def __mul__(self, other):
        if(isinstance(other,float) or isinstance(other,int)):
            result = Matrix([[0 for _ in range(self.n)] for _ in range(self.m)])
            for i in range(self.m):
                for j in range(self.n):
                    result.matrix[i][j] = self.matrix[i][j]*other
            return result


        if other.m != self.n:
            raise Exception("Dimension Mismatch")
        result = Matrix([[0 for _ in range(other.n)] for _ in range(self.m)])
        for i in range(self.m):
            for j in range(other.n):
                for k in range(self.n):
                    result.matrix[i][j] += self.matrix[i][k]*other.matrix[k][j]
        return result
    def __sub__(self, other):
        result = Matrix([[0 for _ in range(self.n)] for _ in range(self.m)])
        if (isinstance(other, int) or isinstance(other,float)):
            for i in range(self.m):
                for j in range(self.n):
                    result.matrix[i][j] = self.matrix[i][j] - other
            return result
        if other.m == 1 and other.n == self.n:
            for i in range(self.m):
                for j in range(self.n):
                    result.matrix[i][j] = self.matrix[i][j] - other.matrix[0][j]
        elif other.n == 1 and other.m == self.m:
            for i in range(self.m):
                for j in range(self.n):
                    result.matrix[i][j] = self.matrix[i][j] - other.matrix[i][0]
        elif other.m == self.m and other.n == self.n:
            for i in range(self.m):
                for j in range(self.n):
                    result.matrix[i][j] = self.matrix[i][j] - other.matrix[i][j]

        else:
            raise Exception("Dimension Mismatch")
        return result
    def __add__(self, other):
        result = Matrix([[0 for _ in range(self.n)] for _ in range(self.m)])
        if (isinstance(other, int) or isinstance(other,float)):
            for i in range(self.m):
                for j in range(self.n):
                    result.matrix[i][j] = self.matrix[i][j] + other
            return result
        if other.m == 1 and other.n == self.n:
            for i in range(self.m):
                for j in range(self.n):
                    result.matrix[i][j] = self.matrix[i][j] + other.matrix[0][j]
        elif other.n == 1 and other.m == self.m:
            for i in range(self.m):
                for j in range(self.n):
                    result.matrix[i][j] = self.matrix[i][j] + other.matrix[i][0]
        elif other.m == self.m and other.n == self.n:
            for i in range(self.m):
                for j in range(self.n):
                    result.matrix[i][j] = self.matrix[i][j] + other.matrix[i][j]

        else:
            raise Exception("Dimension Mismatch")
        return result



    def T(self):
        result = Matrix([[0 for _ in range(self.m)] for _ in range(self.n)])
        for i in range(self.m):
            for j in range(self.n):
                result.matrix[j][i] = self.matrix[i][j]
        result.m = self.n
        result.n = self.m
        return result
    def get_eigen(self, top_n=2):
        eigenvalues, eigenvectors = eigh(self.matrix)
        
        eigenvalues = eigenvalues.real
        eigenvectors = eigenvectors.real
        
        args = np.argsort(eigenvalues)[::-1]
        
        top_eigenvalues = eigenvalues[args][:top_n]
        
        top_eigenvectors = eigenvectors[:, args][:, :top_n]
        
        top_eigenvectors = Matrix(top_eigenvectors.tolist())
        
        return list(top_eigenvalues), top_eigenvectors
    
    def mean(self, axis = 0):
        if axis == 0:
            mean = Matrix([[0 for _ in range(self.n)]])
            for i in range(self.n):
                sum = 0
                for j in range(self.m):
                    sum += self.matrix[j][i]
                mean.matrix[0][i] = sum/self.m
            return mean
        elif axis == 1:
            mean = Matrix([[0 for _ in range(self.m)]])
            for i in range(self.m):
                sum = 0
                for j in range(self.n):
                    sum += self.T().matrix[j][i]
                mean.matrix[0][i] = sum/self.n
            return mean
        elif axis == 2:
            mean = 0
            for i in range(self.m):
                for j in range(self.n):
                    mean += self.matrix[i][j]
            mean /= (self.m*self.n)
            return mean


    def norm(self):
        result = Matrix([[0]])
        if self.n == 1:
            result.matrix[0][0] = (self.T()*self).matrix[0][0]
        if self.m == 1:
            result.matrix[0][0] = (self*self.T()).matrix[0][0]
        return result 
    def get_row(self,i):
        result = Matrix([self.matrix[i]])
        return result
    def get_col(self,i):
        result = Matrix([(self.T()).matrix[i]])
        return result
    
    def inverse(self):
        from numpy.linalg import inv
        result = Matrix([[0 for _ in range(self.n)] for _ in range(self.m)])
        result.matrix = inv(self.matrix)
        return result
    def psinverse(self):
        from numpy.linalg import pinv
        result = Matrix([[0 for _ in range(self.m)] for _ in range(self.n)])
        result.matrix = pinv(self.matrix)
        return result

        

def zeroes(m,n):
    return Matrix([[0 for _ in range(m)] for _ in range(n)])
def diagonal(list_of_vals):
    m = len(list_of_vals)
    D = zeroes(m,m)
    for i in range(m):
        D.matrix[i][i] = list_of_vals[i]
    return D
def distance(x,y):
    if y.m == 1 and x.n == y.n:
        result = zeroes(1,x.m)
        for i in range(x.m):
            row = x.get_row(i)

            dist = (row - y).norm().matrix[0][0]

            result.matrix[i][0] = dist
        return result





       


# print(distance(a,b).matrix)

# _,s = a.get_eigen()
# print(s.matrix)

# b = Matrix([[4],[5],[6]])

# Kernels = {'linear': lambda x,y: (x.T()*y).matrix[0][0], 'polynomial': lambda x,y,p: (1 + (x.T()*y).matrix[0][0])**(p), 'rbf': lambda x,y,s: (((math.exp(-(x - y).norm().matrix[0][0])/(2*s))))}












                



        



    




            
            

        