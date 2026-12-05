#!/usr/bin/env python3
"""Training of the network stored in my_network.pt (file name kept from the organisers' template).

The network was NOT trained in this CPU container. It was trained on a GPU
server with the full project code (preprocess.py and train.py of atlas_project):

    python preprocess.py --raw atlas-train-dataset-1.0.1/train --out data/preprocessed
    python train.py --preprocessed data/preprocessed --output experiments/unet3d_regions --fold all

Training recipe: patches of 64 x 160 x 160 voxels at 3.0 x 1.0 x 1.0 mm, batch 2,
SGD (Nesterov, momentum 0.99, initial learning rate 0.01, polynomial decay),
loss = binary cross-entropy + soft Dice on the regions "whole liver" and
"tumour" with deep supervision, 67 % of the patches centred on liver or tumour,
nnU-Net-style spatial and intensity augmentation.

Running this file prints the configuration and training information stored in my_network.pt.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atlas_seg.config import config_from_json  # noqa: E402
from atlas_seg.utils import torch_load  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-s", "--state_dict", default="my_network.pt", help="model bundle to describe")
    args = parser.parse_args()
    bundle = torch_load(args.state_dict, map_location="cpu", weights_only=True)
    print(__doc__)
    print("models in %s: %d" % (args.state_dict, len(bundle["models"])))
    print("training information:")
    print(json.dumps(json.loads(bundle.get("info_json") or "{}"), indent=2))
    print("configuration:")
    print(json.dumps(config_from_json(bundle["config_json"]), indent=2))


if __name__ == "__main__":
    main()
