FROM python:3.12-slim AS builder

WORKDIR /build
COPY pyproject.toml LICENSE README.md ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip build \
    && python -m build --wheel --outdir /dist

FROM python:3.12-slim

WORKDIR /app
COPY --from=builder /dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm -f /tmp/*.whl

# 8765: Web Audio Bridge + /metrics | 4318: OTLP/HTTP /v1/logs | 5514/udp: Syslog
EXPOSE 8765/tcp 4318/tcp 5514/udp

ENTRYPOINT ["log-sonifier"]
CMD ["--no-audio", "--listen", "udp:0.0.0.0:5514", "--web", "0.0.0.0:8765"]
