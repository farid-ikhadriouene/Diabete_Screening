ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim-bullseye

ARG PYTHON_VERSION=3.11
ARG JAVA_MAJOR_VERSION=11
ARG SPARK_VERSION=3.5.7
ARG SPARK_PACKAGE=hadoop3
ARG POSTGRES_JDBC_VERSION=42.7.4

ENV DEBIAN_FRONTEND=noninteractive \
    SPARK_HOME=/opt/spark \
    JAVA_HOME=/opt/java/openjdk \
    PATH=/opt/spark/bin:/opt/spark/sbin:${PATH} \
    PYSPARK_PYTHON=python3 \
    PYSPARK_DRIVER_PYTHON=python3 \
    PYTHONPATH=/workspace:/opt/spark/python:/opt/spark/python/lib/py4j-0.10.9.7-src.zip \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SPARK_SUBMIT_OPTS=-Dio.netty.tryReflectionSetAccessible=true \
    SPARK_DAEMON_JAVA_OPTS=-Dio.netty.tryReflectionSetAccessible=true

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       bash \
       build-essential \
       ca-certificates \
       curl \
       fonts-dejavu-core \
       git \
       libgomp1 \
       openjdk-${JAVA_MAJOR_VERSION}-jdk-headless \
       procps \
       tini \
    && mkdir -p /opt/java \
    && ln -sfn "$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")" "${JAVA_HOME}" \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p "${SPARK_HOME}" \
    && curl --fail --location --retry 3 \
       "https://archive.apache.org/dist/spark/spark-${SPARK_VERSION}/spark-${SPARK_VERSION}-bin-${SPARK_PACKAGE}.tgz" \
       --output /tmp/spark.tgz \
    && tar --extract --gzip --file /tmp/spark.tgz \
       --directory "${SPARK_HOME}" --strip-components=1 \
    && rm /tmp/spark.tgz \
    && curl --fail --location --retry 3 \
       "https://repo1.maven.org/maven2/org/postgresql/postgresql/${POSTGRES_JDBC_VERSION}/postgresql-${POSTGRES_JDBC_VERSION}.jar" \
       --output "${SPARK_HOME}/jars/postgresql-${POSTGRES_JDBC_VERSION}.jar"

WORKDIR /workspace

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --upgrade pip \
    && python3 -m pip install -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && python3 -c "import sys; assert sys.version_info[:2] == (3, 11), sys.version" \
    && java -XshowSettings:properties -version 2>&1 | grep -q "java.specification.version = 11" \
    && /opt/spark/bin/spark-submit --version \
    && python3 -c "import pyspark; assert pyspark.__version__ == '${SPARK_VERSION}', pyspark.__version__" \
    && python3 -c "import sklearn; assert sklearn.__version__ == '1.8.0', sklearn.__version__"

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["jupyter", "notebook", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--NotebookApp.notebook_dir=/workspace"]
