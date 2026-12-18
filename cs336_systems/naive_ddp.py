import torch
import torch.distributed as dist
import torch.nn as nn

class naive_ddp(nn.Module):
    def __init__(self, model: nn.Module):
        super(naive_ddp, self).__init__()
        self.model = model
        self._parameter_broadcast()

    def _parameter_broadcast(self) -> torch.Tensor:
        for p in self.model.parameters():
            dist.broadcast(p, src=0)

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)
    
    @torch.no_grad()
    def finish_gradient_synchronization(self):
        for p in self.module.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad /= dist.get_world_size()

