# Spark 3.5.3 image with the extra JARs needed for this project baked in, so the
# cluster does not need to download packages at submit time:
#   - hadoop-aws + aws-java-sdk-bundle : the s3a:// connector used to talk to MinIO
#   - postgresql JDBC driver            : lets Spark write results straight to Postgres
# numpy is installed because pyspark.ml imports it on the driver.
FROM spark:3.5.3-scala2.12-java17-python3-ubuntu

USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl python3-pip \
 && pip3 install --no-cache-dir numpy==1.26.4 \
 && rm -rf /var/lib/apt/lists/*

# Versions must match the Hadoop build bundled with Spark 3.5.3 (Hadoop 3.3.4)
RUN cd /opt/spark/jars \
 && curl -fsSLO https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-aws/3.3.4/hadoop-aws-3.3.4.jar \
 && curl -fsSLO https://repo1.maven.org/maven2/com/amazonaws/aws-java-sdk-bundle/1.12.262/aws-java-sdk-bundle-1.12.262.jar \
 && curl -fsSLO https://repo1.maven.org/maven2/org/postgresql/postgresql/42.7.4/postgresql-42.7.4.jar

USER spark
