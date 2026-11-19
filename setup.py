from setuptools import find_packages, setup

setup(
    name="natix_reality",
    version="1.0.0",
    description="Processing code of NATIX-Reality: ego trajectories, map images, road-topology descriptions and aerial images for driving videos.",
    packages=find_packages(include=["natix_reality", "natix_reality.*"]),
)
