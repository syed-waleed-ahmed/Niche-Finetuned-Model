# The closed container in which `fastapi-assistant run-code` runs the code of the answers.
# Only the evaluation uses it; it is never published or deployed.
#
#   docker build -t fastapi-assistant-sandbox eval/sandbox
#
# The limits (no network, no privileges, a read-only file system, memory, processes) are
# in src/fastapi_assistant/sandbox.py, because Docker sets them when a container starts.
FROM python:3.11-slim
COPY requirements.txt /requirements.txt
RUN pip install --no-cache-dir --no-deps --only-binary :all: --require-hashes -r /requirements.txt
COPY runner.py /runner.py
USER 65534:65534
WORKDIR /work
# The time limit is inside, so that it also ends a container nobody waits for any more.
ENTRYPOINT ["timeout", "--signal=KILL", "20", "python", "-I", "-B", "/runner.py"]
