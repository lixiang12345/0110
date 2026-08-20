.PHONY: help evaluate detect taxonomy robustness test all

export PYTHONPATH := src

help:
	@echo "make evaluate    检测 + 对照人工标注算检出率（主命令）"
	@echo "make detect      仅输出检测结果 JSON"
	@echo "make taxonomy    打印幻觉分类体系"
	@echo "make robustness  同义改写鲁棒性探针"
	@echo "make test        跑 pytest"
	@echo "make all         evaluate + robustness + test"

evaluate:
	python3 -m hallucination_detector evaluate

detect:
	python3 -m hallucination_detector detect

taxonomy:
	python3 -m hallucination_detector taxonomy

robustness:
	python3 -m hallucination_detector robustness

test:
	python3 -m pytest

all: evaluate robustness test
