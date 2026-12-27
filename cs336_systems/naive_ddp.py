import torch
import torch.distributed as dist
import torch.nn as nn


class naive_ddp(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        for p in self.module.parameters():
            dist.broadcast(p.data, src=0)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)
    
    @torch.no_grad()
    def finish_gradient_synchronization(self):
        for p in self.module.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad /= dist.get_world_size()

    @torch.no_grad()
    def finish_gradient_synchronization_flattened(self):
        grads = []
        for p in self.module.parameters():
            if p.grad is not None:
                grads.append(p.grad)
        grads_flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(grads_flat, op=dist.ReduceOp.SUM)
        unflattened_grads = torch._utils._unflatten_dense_tensors(grads_flat, grads)
        idx = 0
        for i, p in enumerate(self.module.parameters()):
            if p.grad is not None:
                p.grad = unflattened_grads[idx]
                idx += 1
                p.grad /= dist.get_world_size()

