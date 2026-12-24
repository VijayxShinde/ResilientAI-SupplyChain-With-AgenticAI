# =============================================================================
# ResilientAI — Single Docker image for Airflow + Spark + Python tooling
# Python 3.11 + Java 17 + PySpark 3.5.3 + Hadoop-AWS (S3) + Kafka clients
# =============================================================================
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64 \
    SPARK_HOME=/opt/spark \
    SPARK_VERSION=3.5.3 \
    HADOOP_AWS_VERSION=3.3.4 \
    AWS_SDK_VERSION=1.12.262

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        openjdk-21-jdk-headless \
        curl \
        wget \
        gnupg \
        ca-certificates \
        gcc \
        g++ \
        libffi-dev \
        libssl-dev \
        && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        pyspark==3.5.3 \
        "py4j==0.10.9.7"

# Install Apache Spark
RUN wget -q https://archive.apache.org/dist/spark/spark-3.5.3/spark-3.5.3-bin-hadoop3.tgz \
        && tar -xzf spark-3.5.3-bin-hadoop3.tgz -C /opt/ \
        && mv /opt/spark-3.5.3-bin-hadoop3 /opt/spark \
        && rm spark-3.5.3-bin-hadoop3.tgz

# Install Hadoop-AWS and AWS SDK jars for S3 support in Spark
RUN wget -q https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-aws/3.3.4/hadoop-aws-3.3.4.jar \
        -P /opt/spark/jars/ && \
    wget -q https://repo1.maven.org/maven2/com/amazonaws/aws-java-sdk-bundle/1.12.262/aws-java-sdk-bundle-1.12.262.jar \
        -P /opt/spark/jars/ && \
    wget -q https://repo1.maven.org/maven2/com/amazonaws/aws-java-sdk-core/1.12.262/aws-java-sdk-core-1.12.262.jar \
        -P /opt/spark/jars/ && \
    wget -q https://repo1.maven.org/maven2/com/amazonaws/aws-java-sdk-s3/1.12.262/aws-java-sdk-s3-1.12.262.jar \
        -P /opt/spark/jars/ && \
    wget -q https://repo1.maven.org/maven2/com/amazonaws/aws-java-sdk-sts/1.12.262/aws-java-sdk-sts-1.12.262.jar \
        -P /opt/spark/jars/ && \
    wget -q https://repo1.maven.org/maven2/com/amazonaws/jmespath-java-jmespath/0.1.6/jmespath-java-jmespath-0.1.6.jar \
        -P /opt/spark/jars/

# Install Python application dependencies
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Working directory
WORKDIR /app

# Default command (overridden per service in docker-compose)
CMD ["bash"]
