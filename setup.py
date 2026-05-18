"""
setup.py — package metadata for multi-agent-hotpotqa.

Install in editable mode for development:
    pip install -e .
"""

from setuptools import find_packages, setup

with open("requirements.txt") as f:
    requirements = [
        line.strip()
        for line in f
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="multi-agent-hotpotqa",
    version="0.1.0",
    description=(
        "Multi-agent system for multi-hop QA on HotpotQA. "
        "Orchestrator (Qwen3-8B) routes to specialist agents "
        "(Qwen3-4B) for math, science, and code sub-tasks."
    ),
    author="Nikhil Gangada",
    author_email="ngangada@asu.edu",
    python_requires=">=3.10",
    packages=find_packages(exclude=["tests*", "notebooks*"]),
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4",
            "pytest-asyncio>=0.23",
            "pytest-cov>=4.1",
        ]
    },
    entry_points={
        "console_scripts": [
            "mas-pipeline=scripts.run_pipeline:main",
            "mas-eval=scripts.eval_multiagent:main",
            "mas-train-science=scripts.train_science_specialist:main",
        ]
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
