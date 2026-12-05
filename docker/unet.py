"""Network of my_network.pt (file name kept from the organisers' template).

The implementation is in atlas_seg/network.py: a region-based 3D U-Net
(instance norm, leaky ReLU, strided convolutions, deep supervision during
training) whose two sigmoid outputs are the whole liver and the tumour.
"""
from atlas_seg.network import UNet3D, build_network, describe_network, plan_topology

__all__ = ["UNet3D", "build_network", "describe_network", "load_network", "plan_topology"]


def load_network(path="my_network.pt", index=0):
    """Return (model, config) for model ``index`` of the bundle, on CPU and in eval mode."""
    from atlas_seg.inference import load_models

    models, cfg = load_models(path, device="cpu")
    return models[index], cfg


if __name__ == "__main__":
    model, cfg = load_network()
    print(describe_network(cfg))
