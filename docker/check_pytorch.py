# ensure that PyTorch is correctly installed
import torch

x = torch.rand(5, 3)
print(x)
print("torch", torch.__version__, "| CPU threads:", torch.get_num_threads())
