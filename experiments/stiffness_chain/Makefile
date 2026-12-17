SHELL := /bin/bash
RUN := bash run_python.sh
SEEDS := 0 1 2

.NOTPARALLEL:
.PHONY: test prepare train validate seal generate-test evaluate plots reproduce

test:
	$(RUN) -m unittest discover -s tests -v

prepare:
	mkdir -p data results
	$(RUN) src/train.py prepare

train:
	@set -e; for seed in $(SEEDS); do \
		$(RUN) src/train.py factual --seed $$seed --steps 12000; \
		$(RUN) src/train.py learned --seed $$seed --steps 2500; \
		$(RUN) src/train.py reset --seed $$seed --steps 2500; \
	done

validate:
	$(RUN) src/evaluate.py --split validation --seeds $(SEEDS)

seal:
	$(RUN) src/seal.py freeze

generate-test:
	$(RUN) src/seal.py generate

evaluate:
	$(RUN) src/evaluate.py --split test --seeds $(SEEDS)
	$(RUN) src/evaluate.py --split test_ood --seeds $(SEEDS)
	$(RUN) src/assess.py

plots:
	$(RUN) src/plot_results.py

reproduce:
	@test ! -e results/seal.json && test ! -e data/test.npz && test ! -e data/test_ood.npz || { printf '%s\n' 'Existing final artifacts: use a fresh checkout for reproduction.'; exit 1; }
	$(MAKE) test
	$(MAKE) prepare
	$(MAKE) train
	$(MAKE) validate
	$(MAKE) seal
	$(MAKE) generate-test
	$(MAKE) evaluate
	$(MAKE) plots
