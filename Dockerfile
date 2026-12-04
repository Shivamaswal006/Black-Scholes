FROM python:3.11-slim
RUN apt-get update && apt-get install -y gcc && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements_api.txt .
RUN pip install --no-cache-dir -r requirements_api.txt
COPY solver.c api.py ./
RUN gcc solver.c -O2 -o solver -lm
EXPOSE 10000
CMD uvicorn api:app --host 0.0.0.0 --port ${PORT:-10000}
