FROM python:3.11-alpine AS builder

WORKDIR /app

COPY requirements.txt .

RUN apk add --no-cache --virtual .build-deps \
    gcc \
    musl-dev \
    linux-headers \
    g++ \
    gfortran \
    openblas-dev \
    && pip install --no-cache-dir --user -r requirements.txt \
    && apk del .build-deps

FROM python:3.11-alpine

RUN apk add --no-cache openblas

WORKDIR /app

COPY --from=builder /root/.local /root/.local

COPY . .

ENV PATH=/root/.local/bin:$PATH

EXPOSE 8501

CMD ["streamlit", "run", "dashboard.py", "--server.address=0.0.0.0", "--server.port=8501"]