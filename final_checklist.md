# Project Completion Checklist

## Mandatory Requirements
- [x] **Dataset**: MNIST used.
- [x] **DVC**: `dvc.yaml` and `params.yaml` created. Pipeline implemented.
- [x] **PyTorch DDP**: `src/train_ddp.py` uses `DistributedDataParallel` and `DistributedSampler`.
- [x] **Kubeflow**: `kubeflow_pytorchjob.yaml` defined with Master/Worker replicas.
- [x] **Docker**: Dockerfile created with correct entrypoint.
- [x] **GitHub Actions**: CI workflow `ci.yaml` created for smoke testing.
- [x] **Streamlit**: `app/streamlit_app.py` created (NO Flask).
- [x] **Reproducible**: `requirements.txt` and `dvc.yaml` ensure reproducibility.
- [x] **Structure**: Organized into `src`, `app`, `data`.

## Execution Verification
- [ ] Run `dvc repro` to verify local pipeline.
- [ ] Run `streamlit run app/streamlit_app.py` to verify demo.
- [ ] Push to GitHub and check Actions tab.
