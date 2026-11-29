from setuptools import find_packages, setup

setup(
    name="mug_push_train",
    version="0.1.0",
    packages=find_packages(),
    package_data={"mug_push": ["assets/*.json", "assets/so101/*", "assets/so101/assets/*"]},
    install_requires=[],  # the training image has every dependency
)
