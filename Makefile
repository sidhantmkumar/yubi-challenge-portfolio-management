PYTHON ?= python
PYTHONPATH_ENV = PYTHONPATH=src

.PHONY: run test stress serve docker-run

run:
	PYTHONPATH=src $(PYTHON) -m yubi_pms.cli run

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

stress:
	PYTHONPATH=src $(PYTHON) -m yubi_pms.cli stress

serve:
	PYTHONPATH=src $(PYTHON) -m yubi_pms.cli serve --port 8080

docker-run:
	docker build -t yubi-pms .
	docker run --rm yubi-pms
