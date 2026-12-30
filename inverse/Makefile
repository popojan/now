# Clock Inverse Analyzer

.PHONY: test test-unit test-rendered test-video vectors clean exe venv

# Create virtual environment
venv:
	python3 -m venv venv
	./venv/bin/pip install -r requirements.txt

# Run all tests
test: test-unit test-rendered test-video

# Run unit tests (fast, no video processing)
test-unit:
	./venv/bin/python -m unittest test_inverse

# Run the analyzer on rendered videos: tilt, glare, dark pages, short clips...
test-rendered:
	./venv/bin/python -m unittest test_video

# Regenerate the test vectors from the web page (requires node)
vectors:
	node tools/make_vectors.js > vectors.json

# Run video integration tests (requires test videos)
test-video:
	./run_all_tests.sh

# Build standalone Windows executable (requires PyInstaller)
exe:
	@command -v pyinstaller >/dev/null 2>&1 || { echo "PyInstaller not found. Install with: pip install pyinstaller"; exit 1; }
	pyinstaller --onefile --name clock_inverse \
		--hidden-import=cv2 \
		--hidden-import=numpy \
		main.py
	@echo "Executable created: dist/clock_inverse"

clean:
	rm -rf __pycache__ *.pyc build dist clock_inverse.spec
