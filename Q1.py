import numpy as np
import pandas as pd
from Mixture_Models import MixtureModels
import matplotlib.pyplot as plt
from Clustering import KMeansClustering

def plot_line(x, y, xlabel, ylabel, title, filename, marker=None, markersize=3, markevery=None, color='steelblue', linewidth=2):
    plt.figure(figsize=(12, 7))
    if marker:
        plt.plot(x, y, linewidth=linewidth, color=color, marker=marker, markersize=markersize, markevery=markevery)
    else:
        plt.plot(x, y, linewidth=linewidth, color=color)
    plt.xlabel(xlabel, fontsize=14)
    plt.ylabel(ylabel, fontsize=14)
    plt.title(title, fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()


def plot_bar(categories, values, ylabel, title, filename):
    plt.figure(figsize=(10, 6))
    plt.bar(categories, values)
    plt.ylabel(ylabel, fontsize=14)
    plt.title(title, fontsize=16, fontweight='bold')
    plt.grid(True, axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()


X = pd.read_csv('A2Q1.csv').to_numpy()

bmm = MixtureModels(type = 'bernoulli', k = 4)
log_likelihoods_bernoulli = bmm.EM_bernoulli(X)

plot_line(range(len(log_likelihoods_bernoulli[:20])), log_likelihoods_bernoulli[:20], 
          'Iteration', 'Mean Log-Likelihood', 
          'Bernoulli Mixture Model Convergence', 
          'plots_q1/bernoulli_log_likelihood.png')

gmm = MixtureModels(type = 'gaussian', k = 4)
log_likelihoods_gaussian = gmm.EM_Gaussian(X)

plot_line(range(len(log_likelihoods_gaussian[:20])), log_likelihoods_gaussian[:20], 
          'Iteration', 'Mean Log-Likelihood', 
          'Gaussian Mixture Model Convergence', 
          'plots_q1/gaussian_log_likelihood.png')

Z = np.random.randint(0, 4, size=X.shape[0])
kmeans = KMeansClustering(k=4, X=X, Z=Z)
means, labels, errors = kmeans.lloyds_algorithm()

plot_line(range(len(errors)), errors, 
          'Iteration', 'Within Cluster Sum of Squares', 
          'K-Means Clustering Error Convergence', 
          'plots_q1/kmeans_error.png')



