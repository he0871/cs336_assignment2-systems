import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import time
import yaml
import torch.nn.functional as F

import naive_ddp as naive_ddp 
import cs336_basics.model as model
import cs336_basics.optimizer as optimizer

WARMUP_TIME = 10
MEASURE_TIME = 10

def load_config():
    with open("hyconfig.yaml") as f:
        return yaml.safe_load(f)

def build_model(config):
    device = torch.device(config["device"])

    net = model.BasicsTransformerLM(
        config["vocab_size"],
        config["context_length"],
        config["d_model"],
        config["num_layers"],
        config["num_heads"],
        config["d_ff"],
        config["rope_theta"],
    ).to(device)

    opt = optimizer.AdamW(
        net.parameters(),
        lr=float(config["learning_rate"]),
    )

    return net, opt, device

def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=torch.device(f"cuda:{rank}"))

def distributed_demo(rank, world_size, config):
    torch.cuda.set_device(rank)
    torch.manual_seed(rank)
    setup(rank, world_size)
    data = torch.randint(0, 10, (4, 256), device=f"cuda:{rank}")
    y = torch.randint(0, 10, (4, 256), device=f"cuda:{rank}")

    raw_model, optimizer, device = build_model(config)
    ddp_model = naive_ddp.naive_ddp(raw_model)

    # Warmup
    for _ in range(WARMUP_TIME):
        optimizer.zero_grad()
        logits = ddp_model.forward(data)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()
        ddp_model.finish_gradient_synchronization_flattened()
        optimizer.step()
        dist.barrier()
        torch.cuda.synchronize(device=f"cuda:{rank}")
    
    # Measure
    time_elapsed = 0
    for _ in range(MEASURE_TIME):
        optimizer.zero_grad()
        start = time.perf_counter()
        logits = ddp_model.forward(data)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()
        ddp_model.finish_gradient_synchronization_flattened()
        optimizer.step()
        dist.barrier()
        torch.cuda.synchronize(device=f"cuda:{rank}")
        end = time.perf_counter()
        time_elapsed += end - start
    
    if rank == 0:
        print(f"flattened world size {world_size}, time taken: {time_elapsed / MEASURE_TIME} seconds")

    # Warmup
    for _ in range(WARMUP_TIME):
        optimizer.zero_grad()
        logits = ddp_model.forward(data)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()
        ddp_model.finish_gradient_synchronization()
        optimizer.step()
        dist.barrier()
        torch.cuda.synchronize(device=f"cuda:{rank}")

    # Measure
    time_elapsed = 0
    for _ in range(MEASURE_TIME):
        optimizer.zero_grad()
        start = time.perf_counter()
        logits = ddp_model.forward(data)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()
        ddp_model.finish_gradient_synchronization()
        optimizer.step()
        dist.barrier()
        torch.cuda.synchronize(device=f"cuda:{rank}")
        end = time.perf_counter()
        time_elapsed += end - start

    if rank == 0:
        print(f"original world size {world_size}, time taken: {time_elapsed / MEASURE_TIME} seconds")

    dist.destroy_process_group()

if __name__ == "__main__":
    #with open("distributed_communication_single_node.csv", "w") as f:
    #    writer = csv.writer(f)
    #    writer.writerow(["world_size", "tensor_size", "time"])
    config = load_config()
    
    for world_size in [2, 4]:
        mp.spawn(distributed_demo, args=(world_size, config), nprocs=world_size, join=True)
