from setuptools import setup, find_packages
import os

# setup.py is located
here = os.path.abspath(os.path.dirname(__file__))

readme_path = os.path.join(os.path.dirname(here), "README.md")
requirements_path = os.path.join(here, "requirements.txt")

try:
    with open(readme_path, "r", encoding="utf-8") as fh:
        long_description = fh.read()
except FileNotFoundError:
    long_description = "BookOCR - A specialized OCR system for extracting text from books"

try:
    with open(requirements_path, "r", encoding="utf-8") as fh:
        requirements = fh.read().splitlines()
except FileNotFoundError:
    requirements = []

setup(
    name="bookocr",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="A specialized OCR system for extracting text from books",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/bookocr",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.7",
    install_requires=requirements,
)
