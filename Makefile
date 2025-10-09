# Makefile for python3 virtual env setup
# Authors: Unays Bhad (BHDUNA001), Channing Bellamy (BLLCHA013), Raaziq Parkar (PRKRAA002)
# Date: 8 October 2025

venv: requirements.txt
	python3 -m venv venv
	venv/bin/pip install -r requirements.txt

run:
	jupyter notebook ./main.ipynb

clean:
	rm -rf venv/
	rm -rf __pycache__
	rm -rf .ipynb_checkpoints/

