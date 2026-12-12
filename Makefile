.PHONY: check demo bench verify-long
check:
	python3 -m unittest discover -s tests -v
	python3 -m compileall -q arl benchmarks

demo:
	python3 -m arl.cli

bench:
	python3 -m benchmarks.run

verify-long:
	python3 -m benchmarks.long_check
