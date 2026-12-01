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
        world_size=dist.get_world_size()

        for parameter in self.module.parameters():
            if parameter.grad is None:
                continue

            dist.all_reduce(
                parameter.grad,
                op=dist.ReduceOp.SUM,
            )
            parameter.grad.div_(world_size)

