FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "livekit-agents[google,silero]==1.9.0" \
    livekit-plugins-groq \
    httpx \
    python-dotenv

COPY . .

RUN python agent.py download-files

CMD ["python", "agent.py", "start"]
