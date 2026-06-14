FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

WORKDIR /workspace/osteotwin

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./pyproject.toml
COPY osteotwin ./osteotwin
COPY configs ./configs
COPY tests ./tests

RUN pip install --no-cache-dir -e .

ENTRYPOINT ["osteotwin"]
CMD ["evaluate", "--config", "configs/experiment/_smoke.yaml"]
