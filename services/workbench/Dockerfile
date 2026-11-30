FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --root-user-action=ignore -r /app/requirements.txt

COPY pyproject.toml /app/pyproject.toml
COPY sql /app/sql
COPY data /app/data
COPY src /app/src
RUN pip install --root-user-action=ignore --no-deps .

EXPOSE 8788
CMD ["uvicorn", "workbench.api.app:app", "--host", "0.0.0.0", "--port", "8788"]

FROM runtime AS test

COPY requirements-dev.txt /app/requirements-dev.txt
RUN pip install --root-user-action=ignore -r /app/requirements-dev.txt

COPY Dockerfile /app/Dockerfile
COPY tests /app/tests
CMD ["pytest", "-q"]
