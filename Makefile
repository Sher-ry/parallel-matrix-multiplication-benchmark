BUILD_DIR ?= build
BIN       := $(BUILD_DIR)/matmul_bench

.PHONY: all build verify benchmark quick-benchmark plots gui clean

all: build

build:
	cmake -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release
	cmake --build $(BUILD_DIR) -j

verify: build
	@for algo in seq_naive seq_ikj seq_tiled pthread_naive pthread_ikj pthread_tiled pthread_pool pthread_false_sharing; do \
		echo "Verifying $$algo (N=193, T=6, B=32)..."; \
		$(BIN) --algo $$algo --size 193 --threads 6 --block 32 --warmup 0 --trials 1 --verify || exit 1; \
	done
	@echo "All 8 kernels passed numerical verification!"

quick-benchmark: build
	bash scripts/run_benchmarks.sh --quick

benchmark: build
	bash scripts/run_benchmarks.sh

plots:
	python3 scripts/plot_results.py

gui: build
	python3 gui/server.py

clean:
	rm -rf $(BUILD_DIR)
