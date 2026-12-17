FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libegl1 libgomp1 libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY objmatch ./objmatch

ENV OBJMATCH_WORKDIR=/tmp/objmatch_jobs
EXPOSE 8000
CMD ["uvicorn", "objmatch.api:app", "--host", "0.0.0.0", "--port", "8000"]
