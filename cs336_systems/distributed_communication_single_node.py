import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import time
import csv

WARMUP_ITERATIONS = 5

def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=torch.device(f"cuda:{rank}"))

def distributed_demo(rank, world_size, tensor_size):
    torch.cuda.set_device(rank)
    setup(rank, world_size)
    data = torch.randint(0, 10, (tensor_size,), device=f"cuda:{rank}")
    for _ in range(WARMUP_ITERATIONS):
        dist.all_reduce(data)
    torch.cuda.synchronize(device=f"cuda:{rank}")
    dist.barrier()
    start = time.perf_counter()
    dist.all_reduce(data)
    torch.cuda.synchronize(device=f"cuda:{rank}")
    end = time.perf_counter()
    elapsed = end - start
    if rank == 0:
        print(f"tensor size {tensor_size}, world size {world_size}, time taken: {elapsed} seconds")
        writer.writerow([world_size, tensor_size, elapsed])
    dist.destroy_process_group()

if __name__ == "__main__":
    with open("distributed_communication_single_node.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["world_size", "tensor_size", "time"])
    for world_size in [2, 4, 6]:
        for tensor_size in [1_000_000, 10_000_000, 100_000_000, 1_000_000_000]:
            mp.spawn(distributed_demo, args=(world_size, tensor_size), nprocs=world_size, join=True)
