FROM python:3.11-slim

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install Poetry
RUN pip install --no-cache-dir poetry

# Copy Poetry files
COPY pyproject.toml poetry.lock* ./

# Configure Poetry to not create virtual environment (we're in container)
RUN poetry config virtualenvs.create false

# Install dependencies
RUN poetry install --no-interaction --no-ansi --no-root --only main

# Copy application source code
COPY src/ ./src/

# Create necessary directories and non-root user
RUN mkdir -p data && \
    useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app

# Copy .env.example as template (user should provide their own .env)
COPY .env.example .

# Switch to non-root user
USER appuser

# Set environment variables with defaults
ENV PYTHONUNBUFFERED=1

# Health check (verify process is running)
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD pgrep -f "python -m src.main" || exit 1

# Run the application
CMD ["python", "-m", "src.main"]
