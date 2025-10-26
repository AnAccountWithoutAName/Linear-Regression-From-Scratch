import Helpers
import Linear_Regression
import importlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import norm
importlib.reload(Helpers)
importlib.reload(Linear_Regression)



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


Data = pd.read_csv('A2Q2Data_train - A2Q2Data_train.csv').values.tolist()

X = np.array([row[:-1] for row in Data])
y = np.array([[row[-1]] for row in Data])

bias = np.ones((X.shape[0],1))
X_with_bias = np.concatenate((X,bias),axis=1)

linear_regressor = Linear_Regression.LinearRegression(method = "analytical")
W_ML, loss = linear_regressor.fit(X_with_bias,y)

print(f"Training Error:{loss}")

gd_linear_regressor = Linear_Regression.LinearRegression(method = "gd",lr = 0.001,epochs=40000)
_,_,Wt = gd_linear_regressor.fit(X_with_bias,y)

l2_norm = [norm(w - W_ML) for w in Wt]
plot_line(range(len(l2_norm)), l2_norm, 'Epoch', 'L2 Norm ||w - W_ML||', 
          'Convergence of Gradient Descent to Analytical Solution', 
          'plots_q2/Convergence_of_Gradient_Descent.png', marker='o', markevery=max(1, len(l2_norm)//20))

sgd_linear_regressor = Linear_Regression.LinearRegression(method = "sgd",lr = 0.001,epochs=40000)
_,_,Wt_sgd = sgd_linear_regressor.fit(X_with_bias,y)

l2_norm_sgd = [norm(w - W_ML) for w in Wt_sgd]
plot_line(range(len(l2_norm_sgd)), l2_norm_sgd, 'Epoch', 'L2 Norm ||w - W_ML||', 
          'Convergence of Stochastic Gradient Descent to Analytical Solution', 
          'plots_q2/Convergence_of_stochastic_gradient_descent.png')

lambdas = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
cv_errors = []

for l in lambdas:
    ridge_linear = Linear_Regression.LinearRegression('sgd', regularization='ridge', l=l, epochs=5000)
    print(f"λ = {l}")
    print("-------------------------------------")
    error = ridge_linear.cross_validate(X_with_bias, y, int(0.2*X_with_bias.shape[0]))
    cv_errors.append(error)

plt.figure(figsize=(10, 6))
plt.plot(lambdas, cv_errors, marker='o', linewidth=2, color='steelblue')
plt.xscale('log')
plt.xlabel('Lambda (λ)', fontsize=14)
plt.ylabel('Cross-Validation Error', fontsize=14)
plt.title('Regularization Parameter vs Testing Error', fontsize=16, fontweight='bold')
plt.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig('plots_q2/Ridge_Regression_Cross_Validation.png', dpi=300, bbox_inches='tight')
plt.show()

indices = np.arange(X_with_bias.shape[0])
np.random.shuffle(indices)
split_idx = int(0.8 * X_with_bias.shape[0])

train_indices = indices[:split_idx]
test_indices = indices[split_idx:]

X_train = X_with_bias[train_indices]
y_train = y[train_indices]
X_test = X_with_bias[test_indices]
y_test = y[test_indices]

ridge_linear = Linear_Regression.LinearRegression('gd', regularization='ridge', l=1, epochs=5000, lr=0.001)
ridge_linear.fit(X_train, y_train)

error_method, error_analytical = ridge_linear.compare_weights(W_ML, X_test, y_test)
plot_bar(['Ridge Regression', 'Analytical'], [error_method, error_analytical], 
         'Test Error', 'Test Error Comparison: Ridge Regression vs Analytical Solution', 
         'plots_q2/Ridge_vs_Analytical.png')