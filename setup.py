from setuptools import setup, find_packages
from pathlib import Path

# Read requirements from requirements.txt
requirements_path = Path(__file__).parent / "requirements.txt"
with open(requirements_path, "r", encoding="utf-8") as f:
    requirements = []
    for line in f:
        line = line.strip()
        # Skip empty lines and comments
        if line and not line.startswith("#"):
            requirements.append(line)

setup(
    name="mvtec-segmentation-comparison",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Comparison of HRNet+OCR vs SegFormer for binary defect segmentation on MVTec AD",
    python_requires=">=3.8",
    install_requires=requirements,
    packages=find_packages(include=["data", "data.*", "models", "models.*",
                                     "training", "training.*", "evaluation",
                                     "evaluation.*", "scripts", "scripts.*"]),
)
