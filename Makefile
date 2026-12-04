IMAGE ?= yubi-voiceguard
PY    ?= python3
UID   := $(shell id -u)
GID   := $(shell id -g)

.PHONY: run build scale test local local-test stream audit-sample clean help

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' Makefile | sed 's/:.*##/\t/'

run: build       ## ONE COMMAND: build image (pinned deps + model) and run the full evaluation -> ./out
	@mkdir -p out
	docker run --rm --user $(UID):$(GID) -v "$(CURDIR)/out:/app/out" $(IMAGE)

build:           ## build the container image
	docker build -t $(IMAGE) .

scale: build     ## full-day scale test: generate + audit 100,000 calls (~2-3 min)
	docker run --rm --entrypoint python $(IMAGE) -m voiceguard.scale

test: build      ## run the automated test suite inside the image
	docker run --rm --entrypoint python $(IMAGE) -m pytest -q

local:           ## same end-to-end run without Docker (Python 3.12/3.13)
	$(PY) -m venv .venv
	.venv/bin/pip install --require-hashes --no-deps -r requirements.lock
	PYTHONPATH=src .venv/bin/python -m voiceguard run

local-test:      ## tests without Docker (after `make local`)
	PYTHONPATH=src .venv/bin/python -m pytest -q

stream:          ## watch mid-call interventions on the sample calls
	PYTHONPATH=src .venv/bin/python -m voiceguard stream --input data/sample/calls.jsonl --n 3 --only-flagged

audit-sample:    ## audit the shipped sample (incl. a non-native transcript format)
	PYTHONPATH=src .venv/bin/python -m voiceguard audit --input data/sample/external_format.jsonl --out out/external

clean:           ## remove generated outputs
	rm -rf out artifacts .venv .pytest_cache .hypothesis
