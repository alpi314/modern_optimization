import math
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
### ADAGRAD-NORM OPTIMIZER ###


# Implementation of AdaGrad-Norm optimizer
class Adagradnorm(optim.Optimizer):
    def __init__(self, params, lr=1.0, initial_accumulator_value=1e-2):
        defaults = dict(lr=lr, initial_accumulator_value=initial_accumulator_value)
        super(Adagradnorm, self).__init__(params, defaults)
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                grad = p.data
                if len(grad.size()) == 2:
                    state['sum'] = torch.full((grad.size(0), 1), initial_accumulator_value).to(grad.device)
                elif len(grad.size()) == 4:
                    state['sum'] = torch.full((grad.size(0), 1, 1, 1), initial_accumulator_value).to(grad.device)
                else:
                    state['sum'] = torch.full_like(grad, initial_accumulator_value).to(grad.device)

    def step(self, closure=None):
        loss = None
        if closure is not None: loss = closure()
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None: continue
                grad = p.grad.data
                state = self.state[p]
                if len(grad.size()) == 2:
                    grad_sq = grad.norm(dim=1, p=2, keepdim=True)**2
                elif len(grad.size()) == 4:
                    grad_sq = grad.view(grad.size(0), -1).norm(dim=1, p=2, keepdim=True)**2
                    grad_sq = grad_sq.view(-1, 1, 1, 1)
                else:
                    grad_sq = grad * grad
                state['sum'].add_(grad_sq)
                std = state['sum'].sqrt().add_(1e-10)
                p.data.addcdiv_(grad, std, value=-group['lr'])
        return loss

### MODELS ####
class FulConn2(nn.Module):
    def __init__(self):
        super(FulConn2, self).__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 100), nn.ReLU(),
            nn.Linear(100, 100), nn.ReLU(),
            nn.Linear(100, 10)
        )
    def forward(self, x): return self.net(x)


def run_comparison():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device}...")
    
    eta = 1.0
    epochs = 5
    

    b0_range = torch.logspace(-2, 4, steps=15).tolist()
    
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_loader = DataLoader(datasets.MNIST('./data', train=True, download=True, transform=transform), batch_size=256, shuffle=True)
    test_loader = DataLoader(datasets.MNIST('./data', train=False, transform=transform), batch_size=1000)

    strategies = ['AdaGrad_Norm', 'SGD_Constant', 'SGD_DecaySqrt', 'AdaGrad_Coordinate']
    final_accs = {opt: [] for opt in strategies}
    
    # Ensure same initialization for each optimizer
    torch.save(FulConn2().state_dict(), 'initial_model.pt')

    for b0 in b0_range:
        for opt_name in strategies:
            model = FulConn2().to(device)
            model.load_state_dict(torch.load('initial_model.pt'))
            
            if opt_name == 'AdaGrad_Norm':
                # AdaGrad-Norm
                optimizer = Adagradnorm(model.parameters(), lr=eta, initial_accumulator_value=b0**2)
                scheduler = None
            elif opt_name == 'SGD_Constant':
                # Fixed stepsize 1/b0
                optimizer = optim.SGD(model.parameters(), lr=eta/b0)
                scheduler = None
            elif opt_name == 'SGD_DecaySqrt':
                # Decaying stepsize 1/(b0 * sqrt(t))
                optimizer = optim.SGD(model.parameters(), lr=eta/b0)
                scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0/math.sqrt(step+1))
            elif opt_name == 'AdaGrad_Coordinate':
                # Standard PyTorch Adagrad is coordinate-wise
                optimizer = optim.Adagrad(model.parameters(), lr=eta, initial_accumulator_value=b0**2)
                scheduler = None

            model.train()
            for _ in range(epochs):
                for data, target in train_loader:
                    data, target = data.to(device), target.to(device)
                    optimizer.zero_grad()
                    nn.CrossEntropyLoss()(model(data), target).backward()
                    optimizer.step()
                    if scheduler: scheduler.step()

            model.eval()
            correct = 0
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(device), target.to(device)
                    correct += model(data).argmax(1).eq(target).sum().item()
            acc = 100. * correct / len(test_loader.dataset)
            final_accs[opt_name].append(acc)
            
        print(f"b0: {b0:.2e} done.")

    return b0_range, final_accs

def plot_paper_style(b0_vals, results, dataset_name="MNIST", model_name="FulConn (2-layer)"):
    plt.figure(figsize=(7, 6))
    # try to mathc papers style
    styles = {
        'AdaGrad_Norm':       {'c': 'red',   'marker': 'o', 'ls': '--', 'label': 'AdaGrad_Norm',       'ms': 5},
        'SGD_Constant':       {'c': 'black', 'marker': 's', 'ls': '--', 'label': 'SGD_Constant',       'ms': 5},
        'SGD_DecaySqrt':      {'c': 'blue',  'marker': '<', 'ls': '--', 'label': 'SGD_DecaySqrt',      'ms': 5},
        'AdaGrad_Coordinate': {'c': 'green', 'marker': 'x', 'ls': '--', 'label': 'AdaGrad_Coordinate', 'ms': 6},
    }

    for opt_name, accs in results.items():
        style = styles.get(opt_name, {})
        plt.plot(b0_vals, accs, **style, linewidth=1.5, alpha=0.9)

    plt.xscale('log')
    plt.xlabel('$b_0$', fontsize=14)
    plt.ylabel('Test Accuracy', fontsize=14)
    
    plt.grid(True, which="major", color='gray', linestyle='-', linewidth=0.5, alpha=0.3)
    plt.grid(True, which="minor", color='gray', linestyle=':', linewidth=0.3, alpha=0.2)
    plt.minorticks_off()
    plt.tick_params(axis='both', which='major', labelsize=12)

    plt.ylim(10, 100)
    
    plt.legend(bbox_to_anchor=(0., 1.02, 1., .102), loc='lower left',
               ncol=2, mode="expand", borderaxespad=0., frameon=True)

    plt.title(f"{model_name} on {dataset_name} (Epoch 5)", y=1.18, fontsize=14)
    
    plt.tight_layout()
    filename = f"reproduction_{dataset_name}_{model_name.split()[0]}_epoch5.pdf"
    print(f"Saving plot to {filename}...")
    plt.savefig(filename, format='pdf', bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    b0_vals, results = run_comparison()
    plot_paper_style(b0_vals, results, dataset_name="MNIST", model_name="FulConn2")