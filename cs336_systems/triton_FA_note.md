gcloud compute instances create a2t4 \
    --project=sunny-mark-meal-plan-491103 \
    --zone=us-east1-c  \
    --machine-type=n1-standard-1 \
    --accelerator=type=nvidia-tesla-t4,count=1 \
    --maintenance-policy=TERMINATE \
    --provisioning-model=SPOT \
    --instance-termination-action=STOP \
    --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 \
    --image-project=deeplearning-platform-release \
    --boot-disk-size=200GB


gcloud compute ssh a2t4 \
    --project=sunny-mark-meal-plan-491103 \
    --zone=us-east1-c

git clone https://github.com/he0871/cs336_assignment2-systems.git

pip install uv

echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc

cd cs336_assignment2-systems/

uv venv
uv pip install google-cloud-storage
uv run nsys profile -- python benchmark.py

uv run pytest tests/test_attention.py -k triton -v


# references:
https://github.com/onnxsim/onnxsim/blob/0f76c951ebb16024ee40bbecdd7f8b36500072aa/onnxsim/_triton_w4a16.py#L96


# GPU details
nvidia-smi 
Sun Nov 15 18:43:28 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.178.04             Driver Version: 580.178.04     CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  Tesla T4                       On  |   00000000:00:04.0 Off |                    0 |
| N/A   41C    P8             14W /   70W |       0MiB /  15360MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
