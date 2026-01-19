IMAGE ?= spark-poc
DATA_DIR ?= $(PWD)/data
CACHE_DIR ?= $(PWD)/.cache

DOCKER_RUN = docker run --rm \
	-v "$(DATA_DIR):/app/data" \
	-v "$(CACHE_DIR):/root/.cache" \
	$(IMAGE)

.PHONY: build run pipeline query bronze silver-clean silver-chunk gold embed index

build:
	docker build -t $(IMAGE) .

run:
	$(DOCKER_RUN)

pipeline: bronze silver-clean silver-chunk gold embed index

query:
	$(DOCKER_RUN) python src/ml/query.py

bronze:
	$(DOCKER_RUN) python src/jobs/bronze_ingest.py

silver-clean:
	$(DOCKER_RUN) python src/jobs/silver_clean.py

silver-chunk:
	$(DOCKER_RUN) python src/jobs/silver_chunk.py

gold:
	$(DOCKER_RUN) python src/jobs/gold_knowledge.py

embed:
	$(DOCKER_RUN) python src/ml/embed.py

index:
	$(DOCKER_RUN) python src/ml/faiss_index.py
