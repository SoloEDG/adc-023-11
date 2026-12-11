.PHONY: check demo bench
check:
	python3 -m unittest discover -s tests -v
	python3 -m compileall -q arl

demo:
	python3 -m arl.cli

bench:
	python3 -m benchmarks.run
