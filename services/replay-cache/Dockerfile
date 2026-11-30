FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY replay_cache /app/replay_cache
EXPOSE 8787
CMD ["python", "-m", "replay_cache"]

# Only stage with a third-party install.
FROM runtime AS test
RUN pip install --no-cache-dir pytest==9.2.0
COPY Dockerfile pytest.ini /app/
COPY tests /app/tests
CMD ["pytest", "-q", "-m", "not primitives"]
