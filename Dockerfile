# fuse3v: three thick-slice views in, one 1.76 mm isotropic volume out. CPU only.
FROM python:3.12-slim
RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir numpy==2.1.3 scipy==1.15.3 nibabel==5.4.2
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
WORKDIR /app
COPY . /app
ENTRYPOINT ["python", "/app/fuse3v.py", "auto", "/data", "--out", "/out"]
