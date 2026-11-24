from importlib.metadata import version
import torch
import infilling

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

print("torch      :", torch.__version__)
print("numpy      :", version("numpy"))
print("pretty_midi:", version("pretty_midi"))
print("mps        :", torch.backends.mps.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

x = torch.ones(2, 3, device = device)
print("tenseur    :", x.device, x.sum().item())
print("paquet     :", infilling.__file__)