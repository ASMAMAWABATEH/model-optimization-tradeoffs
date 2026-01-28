# MNIST Model Optimization: MoE, PTQ, and Knowledge Distillation

A research-style, production-quality study of **model optimization trade-offs** using a controlled MNIST benchmark.  
This repository focuses on **mechanistic understanding** of optimization techniques rather than API-level usage.

---

## 📌 Project Overview

This project isolates and evaluates three widely used optimization mechanisms:

- **Mixture of Experts (MoE)**
- **Post-Training Quantization (PTQ)**
- **Knowledge Distillation (KD)**

All methods are implemented modularly and evaluated under **identical training and evaluation conditions** to enable fair comparison across:

- Accuracy
- Inference latency (CPU)
- Model size

The goal is to understand *when* and *why* each optimization helps—or hurts—in practical deployment scenarios.

---

## 🧠 Optimization Techniques

### Mixture of Experts (MoE)
Sparse expert routing using top-k selection. Each input dynamically activates a subset of expert networks, increasing model capacity while limiting per-sample computation. Includes load-balancing regularization to prevent expert collapse.

### Post-Training Quantization (PTQ)
INT8 weight-only quantization applied after training using `torchao`. Demonstrates precision reduction without retraining and highlights hardware/backend dependency of latency gains.

### Knowledge Distillation (KD)
A compact student model is trained using soft targets from a teacher via temperature-scaled KL divergence, enabling improved efficiency without sacrificing accuracy.

---

## 🗂 Repository Structure

model-optimization-tradeoffs/
│
├── mnist_model_optimization_advanced.py # Main experiment runner
├── completcodebase.py # Legacy / reference implementation
├── requirements.txt # Dependencies
├── README.md # Documentation
├── data/ # MNIST dataset


All core logic—including model definitions, MoE routing, PTQ integration, KD training, and evaluation—is contained in  
`mnist_model_optimization_advanced.py` for clarity and reproducibility.

---

## ⚙️ Installation & Usage

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run experiments
python mnist_model_optimization_advanced.py

✨ Key Features

    Baseline fully connected MNIST classifier

    Custom MoE layer with top-k routing and load-balancing loss

    INT8 weight-only PTQ using torchao.quantize_

    Knowledge Distillation via KL-divergence loss

    Unified evaluation of accuracy, latency, and model size

📊 Experimental Results

All experiments were conducted on CPU, batch size 256, trained for 5 epochs.
Model	Accuracy (%)	Size (MB)	Latency (ms)	Notes
Baseline	97.87	1.34	3.25	FP32 feedforward network
PTQ	97.87	1.34	3.05	INT8 weight-only quantization
MoE	97.86	3.19	6.81	Higher capacity, routing overhead
KD	98.05	1.34	2.45	Best accuracy–latency trade-off