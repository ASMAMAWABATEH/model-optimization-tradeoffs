"""
Advanced Model Optimization Mechanics
MoE • PTQ • Knowledge Distillation
MNIST Feedforward Benchmark

Production-grade research implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import time
import copy
import numpy as np
from torchao.quantization import quantize_


# -------------------------------------------------------------------
# Device
# -------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# -------------------------------------------------------------------
# Expert Network
# -------------------------------------------------------------------
class Expert(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)

# -------------------------------------------------------------------
# Mixture of Experts Layer (Vectorized & Stable)
# -------------------------------------------------------------------
class MoELayer(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_experts=4, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

        self.router = nn.Linear(in_dim, num_experts)
        self.experts = nn.ModuleList(
            [Expert(in_dim, hidden_dim) for _ in range(num_experts)]
        )

    def forward(self, x):
        """
        x: [B, D]
        """
        router_logits = self.router(x)                 # [B, E]
        router_probs = F.softmax(router_logits, dim=-1)

        topk_probs, topk_idx = torch.topk(router_probs, self.top_k, dim=-1)

        expert_outputs = torch.zeros(
            x.size(0), self.experts[0].net[-2].out_features,
            device=x.device
        )

        for k in range(self.top_k):
            idx = topk_idx[:, k]
            weight = topk_probs[:, k].unsqueeze(1)

            for e in range(self.num_experts):
                mask = (idx == e)
                if mask.any():
                    expert_out = self.experts[e](x[mask])
                    expert_outputs[mask] += weight[mask] * expert_out

        return expert_outputs, router_logits

    def load_balance_loss(self, router_logits):
        probs = F.softmax(router_logits, dim=-1)  # [B, E]
        expert_usage = probs.mean(dim=0)
        uniform = torch.ones_like(expert_usage) / self.num_experts
        return F.kl_div(expert_usage.log(), uniform, reduction="sum")

# -------------------------------------------------------------------
# Baseline / MoE FFN
# -------------------------------------------------------------------
class MNISTFFN(nn.Module):
    def __init__(self, moe=False, hidden_dim=256):
        super().__init__()
        self.moe = moe

        self.backbone = nn.Sequential(
            nn.Linear(784, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        if moe:
            self.moe_layer = MoELayer(hidden_dim, hidden_dim)
            self.classifier = nn.Linear(hidden_dim, 10)
        else:
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 10)
            )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        features = self.backbone(x)

        if self.moe:
            moe_out, router_logits = self.moe_layer(features)
            logits = self.classifier(moe_out)
            return logits, router_logits

        return self.classifier(features), None

# -------------------------------------------------------------------
# Training Loop (Baseline / MoE / KD)
# -------------------------------------------------------------------
def train(
    model,
    train_loader,
    test_loader,
    epochs=5,
    kd_teacher=None,
    alpha=0.9,
    temperature=4.0
):
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    ce_loss = nn.CrossEntropyLoss()

    model.to(DEVICE)

    for epoch in range(epochs):
        model.train()
        correct, total, total_loss = 0, 0, 0

        for data, target in train_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()

            logits, router_logits = model(data)
            loss = ce_loss(logits, target)

            if router_logits is not None:
                loss += 0.01 * model.moe_layer.load_balance_loss(router_logits)

            if kd_teacher is not None:
                with torch.no_grad():
                    teacher_logits, _ = kd_teacher(data)

                kd_loss = F.kl_div(
                    F.log_softmax(logits / temperature, dim=1),
                    F.softmax(teacher_logits / temperature, dim=1),
                    reduction="batchmean"
                ) * (temperature ** 2)

                loss = alpha * loss + (1 - alpha) * kd_loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (logits.argmax(1) == target).sum().item()
            total += target.size(0)

        acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{epochs}] | Loss {total_loss:.3f} | Train Acc {acc:.2f}%")

    return model

# -------------------------------------------------------------------
# Post-Training Quantization (Industry-Grade)
# -------------------------------------------------------------------
def apply_ptq(model):
    model.eval()

    try:
        from torchao.quantization import quantize_
        from torchao.quantization.quant_api import int8_weight_only

        quantize_(model, int8_weight_only())
        print("Applied torchao INT8 PTQ")

    except Exception as e:
        print(f"PTQ skipped: {e}")

    return model


# -------------------------------------------------------------------
# Evaluation
# -------------------------------------------------------------------
def evaluate(model, loader):
    model.eval()
    correct, latency = 0, []

    with torch.no_grad():
        for data, target in loader:
            start = time.time()
            logits, _ = model(data)
            latency.append((time.time() - start) * 1000)
            correct += (logits.argmax(1) == target).sum().item()

    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6

    return {
        "accuracy": round(100 * correct / len(loader.dataset), 2),
        "latency_ms": round(np.mean(latency), 2),
        "size_mb": round(size_mb, 2)
    }

# -------------------------------------------------------------------
# Main Experiment
# -------------------------------------------------------------------
if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_ds = torchvision.datasets.MNIST("data", train=True, download=True, transform=transform)
    test_ds = torchvision.datasets.MNIST("data", train=False, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256)

    print("\nTraining Baseline")
    baseline = train(MNISTFFN(), train_loader, test_loader)
    baseline_ptq = apply_ptq(baseline)

    print("\nTraining MoE")
    moe = train(MNISTFFN(moe=True), train_loader, test_loader)

    print("\nTraining KD Student")
    teacher = copy.deepcopy(baseline)
    kd_student = train(MNISTFFN(), train_loader, test_loader, kd_teacher=teacher)

    results = {
        "Baseline": evaluate(baseline, test_loader),
        "PTQ": evaluate(baseline_ptq, test_loader),
        "MoE": evaluate(moe, test_loader),
        "KD": evaluate(kd_student, test_loader),
    }

    print("\nFINAL RESULTS")
    for k, v in results.items():
        print(f"{k:<10} | Acc {v['accuracy']}% | Size {v['size_mb']}MB | Lat {v['latency_ms']}ms")
