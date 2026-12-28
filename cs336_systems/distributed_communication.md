gcloud compute machine-types list --zones us-east1-c | grep g2

# Run Pods
https://console.runpod.io/pods?id=2m1e8qw5l9i3gz&inspectorTab=connect

git clone https://github.com/he0871/cs336_assignment2-systems.git

cd cs336_assignment2-systems/

pip install uv

uv venv

cd cs336_systems/

NCCL_DEBUG=INFO python distributed_communication_single_node.py

export UV_CACHE_DIR=/root/.cache/uv
NCCL_DEBUG=INFO uv run python ddp_benchmark.py

---------------

cd /cs336_assignment2-systems
export UV_CACHE_DIR=/tmp/uv-cache
uv run pytest tests/test_ddp.py


# result 
```

root@777697e9cf0f:/cs336_assignment2-systems/cs336_systems# python distributed_communication_single_node.py
tensor size 1000000, world size 2, time taken: 0.0007952449377626181 seconds
tensor size 10000000, world size 2, time taken: 0.007288485066965222 seconds
tensor size 1000000000, world size 2, time taken: 0.7200683560222387 seconds
tensor size 1000000000, world size 2, time taken: 0.7201631788630038 seconds
tensor size 1000000, world size 4, time taken: 0.001335865119472146 seconds
tensor size 10000000, world size 4, time taken: 0.012263895012438297 seconds
tensor size 1000000000, world size 4, time taken: 1.194861349882558 seconds
tensor size 1000000000, world size 4, time taken: 1.1964223249815404 seconds
tensor size 1000000, world size 6, time taken: 0.001452761935070157 seconds
tensor size 10000000, world size 6, time taken: 0.013105639955028892 seconds
tensor size 1000000000, world size 6, time taken: 1.2743706291075796 seconds
tensor size 1000000000, world size 6, time taken: 1.2740438431501389 seconds
```


