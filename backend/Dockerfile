# Development Dockerfile - enables hot reload
FROM --platform=linux/amd64 python:3.11-slim

WORKDIR /app

# Install libc6 so the x86-64 PotreeConverter ELF binary can find its
# dynamic linker (/lib64/ld-linux-x86-64.so.2).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libc6 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Don't copy code - it will be mounted as volume
# This allows hot reload

EXPOSE 8080

# Flask will auto-reload on file changes
CMD ["python", "server.py"]
