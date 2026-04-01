# Stage 1: Build stage
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS builder

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    build-essential \
    pkg-config \
    libssl-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Rust
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /app

# Copy project files
COPY . .

# CRITICAL FIX: Set these env vars so Candle doesn't try to run nvidia-smi during build
# 80 is for A100/H100 (DigitalOcean GPUs), 89 is for RTX 40 series.
ENV CUDA_COMPUTE_CAP=80
ENV CANDLE_SKIP_CHECK=1

# Build the application
RUN cargo build --release

# Stage 2: Runtime stage
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

# Install SSL certificates so the app can download the model from Hugging Face
RUN apt-get update && apt-get install -y \
    libssl-dev \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Ensure HF endpoint is set correctly
ENV HF_ENDPOINT=https://huggingface.co

# Match the binary name from your Cargo.toml
COPY --from=builder /app/target/release/docker-explainer .
COPY --from=builder /app/static ./static

EXPOSE 8080

# Run the app
CMD ["./docker-explainer"]