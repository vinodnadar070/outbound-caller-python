FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "livekit-agents[google,silero]>=1.0.0" \
    httpx \
    python-dotenv

COPY . .

RUN python agent.py download-files

CMD ["python", "agent.py", "start"]
