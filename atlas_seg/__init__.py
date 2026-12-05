"""ATLAS challenge: liver and liver-tumour segmentation on contrast-enhanced MRI.

The package is split so that the Docker image only needs the inference part:

* inference side : config, io_utils, preprocessing, network, inference, postprocess, utils
* training side  : data, augment, loss (only used by train.py on the GPU server)
"""

__version__ = "1.0.0"
