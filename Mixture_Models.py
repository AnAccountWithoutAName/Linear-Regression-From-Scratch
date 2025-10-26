import numpy as np
import matplotlib.pyplot as plt
class MixtureModels():
    def __init__(self,type,k):
        self.type = type
        self.k = k
        self.p = None
        self.resp = None
        self.sigma = None
    def EM_bernoulli(self, X, num_assignments=100, max_iter=100, tol=1e-6):
            prev_p = None
            prev_pi = None
            all_log_likelihoods = []
            for assignment in range(num_assignments):
                np.random.seed(assignment)
                
                self.p = np.random.uniform(0.25,0.75,size = (self.k,X.shape[1]))
                self.pi = np.random.dirichlet(np.ones(self.k))
                self.resp = np.zeros((self.k,X.shape[0]))

                log_likelihoods = []

                for _ in range(max_iter):
                    p_safe = np.clip(self.p, 1e-10, 1 - 1e-10)
                    
                    log_probs = np.sum(X[np.newaxis, :, :] * np.log(p_safe[:, np.newaxis, :]) + 
                                      (1 - X[np.newaxis, :, :]) * np.log(1 - p_safe[:, np.newaxis, :]), axis=2)
                    
                    weighted_probs = np.log(self.pi[:, np.newaxis] + 1e-10) + log_probs
                    log_sum = np.logaddexp.reduce(weighted_probs, axis=0)
                    self.resp = np.exp(weighted_probs - log_sum[np.newaxis, :])
                    
                    self.pi = np.mean(self.resp, axis=1)
                    self.p = (self.resp @ X + 1e-10) / (np.sum(self.resp, axis=1)[:, np.newaxis] + 2e-10)
                    self.p = np.clip(self.p, 1e-10, 1 - 1e-10)
                    
                    log_likelihood = np.sum(log_sum)
                    log_likelihoods.append(log_likelihood)
                    
                    prev_p = self.p.copy()
                    prev_pi = self.pi.copy()
                
                all_log_likelihoods.append(log_likelihoods)
            
            return np.mean(all_log_likelihoods,axis = 0)
    def EM_Gaussian(self, X, num_assignments=100, max_iter=100, tol=1e-6):
        prev_mu = None
        prev_sigma = None
        prev_pi = None
        all_log_likelihoods = []
        for assignment in range(num_assignments):
            np.random.seed(assignment)
            
            self.mu = X[np.random.choice(X.shape[0], self.k, replace=False)]
            self.sigma = np.array([np.eye(X.shape[1]) for _ in range(self.k)])
            self.pi = np.random.dirichlet(np.ones(self.k))
            self.resp = np.zeros((self.k, X.shape[0]))

            log_likelihoods = []

            for _ in range(max_iter):
                log_probs = np.zeros((self.k, X.shape[0]))
                for j in range(self.k):
                    diff = X - self.mu[j]
                    sigma_inv = np.linalg.inv(self.sigma[j] + 1e-6 * np.eye(X.shape[1]))
                    sigma_det = np.linalg.det(self.sigma[j] + 1e-6 * np.eye(X.shape[1]))
                    log_probs[j] = -0.5 * (X.shape[1] * np.log(2 * np.pi) + np.log(sigma_det) + 
                                        np.sum(diff @ sigma_inv * diff, axis=1))
                
                weighted_probs = np.log(self.pi[:, np.newaxis] + 1e-10) + log_probs
                log_sum = np.logaddexp.reduce(weighted_probs, axis=0)
                self.resp = np.exp(weighted_probs - log_sum[np.newaxis, :])
                
                self.pi = np.mean(self.resp, axis=1)
                
                for j in range(self.k):
                    self.mu[j] = (self.resp[j] @ X) / np.sum(self.resp[j])
                    diff = X - self.mu[j]
                    self.sigma[j] = (self.resp[j][:, np.newaxis] * diff).T @ diff / np.sum(self.resp[j])
                    self.sigma[j] += 1e-6 * np.eye(X.shape[1])
                
                log_likelihood = np.sum(log_sum)
                log_likelihoods.append(log_likelihood)
                
                prev_mu = self.mu.copy()
                prev_sigma = self.sigma.copy()
                prev_pi = self.pi.copy()
            
            all_log_likelihoods.append(log_likelihoods)
        
        return np.mean(all_log_likelihoods, axis=0)
                    
                    
    def bernoulli_probs(self,X,i):
        prob = np.power(self.p[i],X)*np.power(1-self.p[i],1-X)
        return np.prod(prob)
    
    def log_likelihood(self,X):
            if self.type == 'bernoulli':
                ll = 0
                for n in range(X.shape[0]):
                    ll += np.log(np.sum([self.pi[i]*self.bernoulli_probs(X[n],i) for i in range(self.k)]))
                return ll