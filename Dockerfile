# CA2Point (IROS 2025) - inference demo with the released weights, CPU or GPU.
#   docker build -t osrr/meng152634__ca2point:demo .
#   docker run --rm --init osrr/meng152634__ca2point:demo            # demo.ipynb, headless, offline, on the CPU
# HPatches evaluation (data not in the image): see docker/eval_hpatches.py and CLAUDE.md
FROM python:3.10-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
# the dependencies of torch come from PyPI first: the PyTorch index now offers source packages that do not build there
RUN pip install --no-cache-dir numpy==1.26.4 typing-extensions==4.12.2 sympy==1.13.3 networkx==3.4.2 jinja2==3.1.4 \
    fsspec==2024.10.0 filelock==3.16.1 pillow==11.0.0 requests==2.32.3 mpmath==1.3.0 markupsafe==3.0.2
RUN pip install --no-cache-dir torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
RUN pip install --no-cache-dir opencv-python-headless==4.8.1.78 matplotlib==3.8.2 scipy==1.14.1 \
    kornia==0.7.0 nbclient==0.10.0 nbformat==5.10.4 ipykernel==6.29.5

WORKDIR /opt/CA2Point
COPY . .
# weights/model-49.pt is a Git LFS pointer in a plain clone: fetch the object (checked by SHA-256)
RUN python docker/fetch_weights.py weights/model-49.pt

RUN useradd -m demo
USER demo
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/CA2Point:/opt/CA2Point/docker
CMD ["python", "docker/run_demo.py"]
