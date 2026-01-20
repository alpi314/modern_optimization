import matplotlib.pyplot as plt
import numpy as np

M = 1000
N = 100
NOISE_STD = 20
TARGET_EPSILON = 0.1
NUM_RUNS = 10
NUM_ITERS = 3000
FIXED_VARIANCE = False

### Figure replication settings:
# M = 1000, NOISE_STD = 0.1, FIXED_VARIANCE = True
# M = 1000, NOISE_STD = 20, FIXED_VARIANCE = False
# M = 1000, NOISE_STD = 0.1, FIXED_VARIANCE = False

# M = 50, NOISE_STD = 0.1, FIXED_VARIANCE = True
# M = 50, NOISE_STD = 20, FIXED_VARIANCE = False
# M = 50, NOISE_STD = 0.1, FIXED_VARIANCE = False

def generate_system(fixed_variance):
    x_true = np.random.randn(N)
    x_true = x_true / np.linalg.norm(x_true)

    A = np.zeros((M, N))
    for i in range(M):
        var = (i + 1) if not fixed_variance else 1.0
        A[i, :] = np.random.normal(0, np.sqrt(var), size=N)
    
    noise = np.random.normal(0, NOISE_STD, size=M)
    b = A @ x_true + noise

    x_star = np.linalg.lstsq(A, b, rcond=None)[0]
    return A, b, x_star

def get_strategy_params(A, b, x_star, lambd, epsilon):
    L_i = M * np.sum(A**2, axis=1)
    L_bar, L_sup, L_inf = np.mean(L_i), np.max(L_i), np.min(L_i)
    # Old (Wrong for M < N):
    mu = np.min(np.linalg.eigvalsh(A.T @ A)) 
    print(f"Old mu: {mu}")

    # New (Correct for M < N):
    ##mu = np.min(np.linalg.eigvalsh(A @ A.T))
    #print(f"New mu: {mu}")
    
    sigma_sq_base = np.sum((A @ x_star - b)**2 * L_i) / M

    w = lambd + (1.0 - lambd) * (L_i / L_bar)
    probs = w / np.sum(w)

    # step size choice according to a given theoretical safe bound
    if lambd == 1.0:
        gamma = mu * epsilon / (2 * epsilon * mu * L_sup + 2* sigma_sq_base)
    elif lambd == 0.0:
        gamma = mu * epsilon / (2 * epsilon * mu * L_bar + 2 * (L_bar / L_inf) * sigma_sq_base)
    else:
        L_w_actual = np.max(L_i / w)
        sigma_w_actual = np.sum(((A @ x_star - b)**2 * L_i) / w)
        gamma = (mu * epsilon) / (2 * (epsilon * mu * L_w_actual + sigma_sq_base))
    return gamma, w, probs

strategies = {
    1.0: {'label': 'Unweighted (1)', 'style': 'k:', 'errors': np.zeros(NUM_ITERS)},
    0.2: {'label': 'Partial (0.2)', 'style': 'r--', 'errors': np.zeros(NUM_ITERS)},
    0.0: {'label': 'Fully Weighted (0)', 'style': 'k-', 'errors': np.zeros(NUM_ITERS)}
}

print(f"Simulating {NUM_RUNS} runs...")

for run in range(NUM_RUNS):
    A, b, x_star = generate_system(FIXED_VARIANCE)
    x_init = np.random.randn(N)
    #x_init = x_init / np.linalg.norm(x_init)
    f_star = 0.5 * np.sum((A @ x_star - b)**2)
    
    for lam in strategies:
        gamma, w, probs = get_strategy_params(A, b, x_star, lam, TARGET_EPSILON)
        
        trajectory = []
        indices = np.random.choice(M, size=NUM_ITERS, p=probs)
        x = x_init.copy()
        for k in range(NUM_ITERS):
            i = indices[k]
            residual = np.dot(A[i], x) - b[i]
            x = x - (gamma / w[i]) * (M * residual * A[i])
            f_x = 0.5 * np.sum((A @ x - b)**2)
            #dist = np.sum((x - x_star)**2)
            #dist = max(dist, 1e-1)
            dist = f_x - f_star
            trajectory.append(dist)
            
        strategies[lam]['errors'] += np.array(trajectory)

plt.figure(figsize=(8, 6))
plt.minorticks_off()
for lam, data in strategies.items():
    avg_error = data['errors'] / NUM_RUNS
    plt.plot(avg_error, data['style'], label=data['label'], linewidth=1.5)

plt.yscale('log')
plt.xlabel('Iteration $k$')
plt.ylabel('Error $||x_k - x_*||^2$')
plt.title(f'Replication of Figure (Fixed Variance: {FIXED_VARIANCE}, Noise: {NOISE_STD})')
plt.legend()
plt.minorticks_off()


plt.grid(True, which="major", alpha=0.3)
plt.minorticks_off()
plt.show()