# Use the nano-RLM checkout as the build context.
FROM python:3.12-slim
WORKDIR /opt
COPY pyproject.toml ./
RUN python -c "import tomllib; print(*tomllib.load(open('pyproject.toml','rb'))['project']['dependencies'],sep='\\n')" > requirements.txt \
    && pip install --no-cache-dir -r requirements.txt matplotlib
COPY src/rlm /nano/rlm
