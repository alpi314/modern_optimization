import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import sys

### ADAGRAD-NORM WITH MOMENTUM OPTIMIZER ###

# Optimizer: AdaGrad-Norm with Momentum
class AdagradNormMomentum(optim.Optimizer):
    def __init__(self, params, lr=1.0, b0=0.1, beta=0.9):
        defaults = dict(lr=lr, b0=b0, beta=beta)
        super(AdagradNormMomentum, self).__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None: loss = closure()

        for group in self.param_groups:
            beta = group['beta']
            lr = group['lr']
            b0_init = group['b0']
            
            for p in group['params']:
                if p.grad is None: continue
                grad = p.grad.data
                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['momentum_buffer'] = torch.zeros_like(p.data)
                    
                    if len(grad.size()) == 4:
                        state['b_sq'] = torch.full((grad.size(0), 1, 1, 1), b0_init**2, device=grad.device)
                    elif len(grad.size()) == 2:
                        state['b_sq'] = torch.full((grad.size(0), 1), b0_init**2, device=grad.device)
                    else:
                        state['b_sq'] = torch.full_like(grad, b0_init**2, device=grad.device)

                v = state['momentum_buffer']
                b_sq = state['b_sq']

                
                v.mul_(beta).add_(grad, alpha=(1 - beta))
                
                if len(grad.size()) == 4:
                    grad_norm_sq = grad.view(grad.size(0), -1).norm(dim=1, p=2, keepdim=True)**2
                    grad_norm_sq = grad_norm_sq.view(-1, 1, 1, 1)
                elif len(grad.size()) == 2:
                    grad_norm_sq = grad.norm(dim=1, p=2, keepdim=True)**2
                else:
                    grad_norm_sq = grad * grad
                
                b_sq.add_(grad_norm_sq)
                

                denom = b_sq.sqrt().add_(1e-10) 
                
                p.data.addcdiv_(v, denom, value=-lr)

        return loss


def get_cifar_resnet():

    model = models.resnet18(num_classes=10)
    
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.affine = False 
            
    return model


def run_cifar_experiment():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running CIFAR-10 Experiment on {device}...")
    print("Note: This experiment requires significant GPU time.")

    EPOCHS = 10
    BATCH_SIZE = 128
    MOMENTUM = 0.9 
    ETA = 1.0
    
    # Standard CIFAR-10 normalization
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    train_loader = DataLoader(datasets.CIFAR10('./data', train=True, download=True, transform=transform_train), 
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    test_loader = DataLoader(datasets.CIFAR10('./data', train=False, transform=transform_test), 
                             batch_size=1000, num_workers=2)

    b0_vals = torch.logspace(-2, 4, steps=10).tolist()
    
    strategies = {
        'AdaGrad_Norm_Mom': {'acc': [], 'color': 'red', 'marker': 'o', 'label': 'AdaGrad-Norm (M=0.9)'},
        'SGD_Mom':          {'acc': [], 'color': 'black', 'marker': 's', 'label': 'SGD (M=0.9)'}
    }

    torch.save(get_cifar_resnet().state_dict(), 'cifar_init.pt')

    for b0 in b0_vals:
        print(f"\nTesting b0 = {b0:.2e}")
        
        for name, data in strategies.items():
            model = get_cifar_resnet().to(device)
            model.load_state_dict(torch.load('cifar_init.pt'))
            
            if name == 'AdaGrad_Norm_Mom':
                optimizer = AdagradNormMomentum(model.parameters(), lr=ETA, b0=b0, beta=MOMENTUM)
            elif name == 'SGD_Mom':
                optimizer = optim.SGD(model.parameters(), lr=ETA/b0, momentum=MOMENTUM)

            model.train()
            for epoch in range(EPOCHS):
                correct_train = 0
                total_train = 0
                for imgs, labels in train_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    optimizer.zero_grad()
                    output = model(imgs)
                    loss = nn.CrossEntropyLoss()(output, labels)
                    loss.backward()
                    optimizer.step()
                    
                    _, predicted = output.max(1)
                    total_train += labels.size(0)
                    correct_train += predicted.eq(labels).sum().item()
                
                # DEBUG
                print(f"  Epoch {epoch+1}/{EPOCHS} | Train Acc: {100.*correct_train/total_train:.1f}%")
            
            model.eval()
            correct = 0
            with torch.no_grad():
                for imgs, labels in test_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    correct += model(imgs).argmax(1).eq(labels).sum().item()
            
            acc = 100. * correct / len(test_loader.dataset)
            data['acc'].append(acc)
            
            print(f"  {name:20}: Test Acc = {acc:.2f}%")
            sys.stdout.flush()

    return b0_vals, strategies


def plot_figure_6(b0_vals, strategies):
    plt.figure(figsize=(7, 6))
    
    for name, data in strategies.items():
        plt.plot(b0_vals, data['acc'], 
                 color=data['color'], marker=data['marker'], linestyle='--', 
                 linewidth=1.5, label=data['label'], markersize=6)

    plt.xscale('log')
    plt.xlabel('$b_0$', fontsize=14)
    plt.ylabel('Test Accuracy (%)', fontsize=14)
    
    # Grid styling to match paper
    plt.grid(True, which="major", color='gray', linestyle='-', linewidth=0.5, alpha=0.3)
    plt.grid(True, which="minor", color='gray', linestyle=':', linewidth=0.3, alpha=0.2)
    plt.minorticks_off()
    
    plt.legend(bbox_to_anchor=(0., 1.02, 1., .102), loc='lower left',
               ncol=2, mode="expand", borderaxespad=0., frameon=True)
    
    plt.title('ResNet-18 (CIFAR-10) w/ Momentum\n(BatchNorm Affine=False)', y=1.12, fontsize=12)
    
    plt.tight_layout()
    filename = 'figure6_replication.pdf'
    print(f"\nSaving plot to {filename}")
    plt.savefig(filename, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    b0_vals, strategies = run_cifar_experiment()
    plot_figure_6(b0_vals, strategies)