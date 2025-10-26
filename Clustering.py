import numpy as np

class KMeansClustering():
    def __init__(self, k, X, Z):
        self.X = X
        self.Z = Z
        self.k = k
        self.means = None
        self.error = None
        self.errors = []
        
    def compute_means(self):
        self.means = np.zeros((self.k, self.X.shape[1]))
        counts = np.zeros(self.k)
        
        for i in range(self.X.shape[0]):
            cluster = self.Z[i]
            self.means[cluster] += self.X[i]
            counts[cluster] += 1
        
        for j in range(self.k):
            if counts[j] > 0:
                self.means[j] /= counts[j]
        
        return self.means
    
    def reassign_datapoints(self):
        distances = np.zeros((self.k, self.X.shape[0]))
        
        for j in range(self.k):
            distances[j] = np.linalg.norm(self.X - self.means[j], axis=1)
        
        self.Z = np.argmin(distances, axis=0)
        self.error = np.sum(np.min(distances, axis=0)**2)
        self.errors.append(self.error.copy())
    
    def lloyds_algorithm(self, max_iter=1000):
        n = 0
        while n < max_iter:
            prev_z = self.Z.copy()
            self.compute_means()
            self.reassign_datapoints()
            
            if np.array_equal(prev_z, self.Z):
                break
            n += 1
        
        print(f"Converged in {n} iterations")
        return self.means, self.Z, self.errors