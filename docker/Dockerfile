# ATLAS challenge - CPU inference image (liver + tumour segmentation on CE-MRI).
# Same layout as the organisers' example (virtual env in /opt/venv, code in /app),
# but based on a maintained image: ubuntu:23.04 of the example is end-of-life and
# its package mirrors are gone, so `apt-get update` no longer works there.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

COPY requirements.txt .
# Dependencies (including torch's) from PyPI first; then only torch itself from the
# PyTorch CPU index, so no other package is ever taken from that index.
RUN pip install --upgrade pip \
 && pip install -r requirements.txt "typing-extensions>=4.8.0" filelock networkx jinja2 fsspec "sympy==1.13.1" \
 && pip install --no-deps torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip check

WORKDIR /app
COPY check_pytorch.py my_network_infer.py my_network_train.py unet.py my_network.pt ./
COPY atlas_seg ./atlas_seg
RUN mkdir -p /app/MRIImages

# launch a bash shell, as in the example container
CMD ["bash"]
