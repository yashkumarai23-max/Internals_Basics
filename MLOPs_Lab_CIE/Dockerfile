FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the full project
COPY . .

# Default entrypoint runs the CLI predictor
ENTRYPOINT ["python", "src/predict_cli.py"]
