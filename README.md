# Distributed PyTorch Model Training with DVC & Kubeflow

This project demonstrates an end-to-end MLOps pipeline for training a PyTorch model on the MNIST dataset using **Distributed Data Parallel (DDP)** training on **Kubeflow**.

## \U0001F6E0\uFE0F Tech Stack

- **PyTorch**: Deep learning framework with DDP for distributed training.
- **DVC**: Data Version Control for reproducing pipelines.
- **Kubeflow**: Distributed training orchestration on Kubernetes (using PyTorchJob).
- **Docker**: Containerization.
- **GitHub Actions**: Continuous Integration.
- **Streamlit**: Interactive web app for model inference.

---

## \U0001F4C2 Project Structure

```
├── .github/workflows/   # CI/CD
├── app/                 # Streamlit application
├── data/                # Data storage (ignored by git)
├── src/                 # Source code
│   ├── model.py         # Neural Network Architecture
│   ├── preprocess.py    # Data preparation
│   ├── train_ddp.py     # DDP Training script
│   └── evaluate.py      # Evaluation script
├── dvc.yaml             # DVC Pipeline definition
├── params.yaml          # Configuration parameters
├── Dockerfile           # Container definition
├── kubeflow_pytorchjob.yaml # Kubeflow manifest
└── requirements.txt     # Python dependencies
```

## \U0001F680 How to Run

### 1. Local Setup

First, install dependencies:
```bash
pip install -r requirements.txt
```

### 2. DVC Pipeline

Run the entire pipeline (processing + training) using DVC. This ensures reproducibility.
```bash
dvc repro
```
This command will:
1. execute `src/preprocess.py` to download/prepare data.
2. execute `src/train_ddp.py` to train the model locally.

### 3. Distributed Training with Kubeflow

To scale training, we use Kubeflow.

**Step 1: Build Docker Image**
```bash
docker build -t your-docker-username/mnist-ddp:latest .
docker push your-docker-username/mnist-ddp:latest
```

**Step 2: Update Manifest**
Edit `kubeflow_pytorchjob.yaml` and replace the image name with your pushed image.

**Step 3: Submit Job**
```bash
kubectl apply -f kubeflow_pytorchjob.yaml
```

**Step 4: Monitor**
```bash
kubectl get pytorchjobs
kubectl logs -f mnist-ddp-dist-master-0
```

### 4. Evaluation & Demo

Once training is complete (locally or passing the model from Kubeflow), run the demo app:

```bash
streamlit run app/streamlit_app.py
```

## \U0001F4DD Configuration

Modify `params.yaml` to change hyperparameters:
```yaml
train:
  batch_size: 64
  epochs: 5
  lr: 0.01
```

## \U0001F50D Key Concepts

- **DVC**: Tracks `dvc.yaml` and locks dependencies. Changing `params.yaml` triggers re-execution.
- **PyTorch DDP**: `src/train_ddp.py` uses `torch.distributed` to sync gradients across multiple workers.
- **Kubeflow PyTorchJob**: Manages the `Master` and `Worker` pods, setting up environment variables (`MASTER_ADDR`, `WORLD_SIZE`) automatically for DDP.
