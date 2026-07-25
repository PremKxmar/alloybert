"""AlloyBERT — language-model representations for alloy property prediction.

The package is organised so that each concern can be exercised on its own:

* :mod:`alloybert.config`            typed, validated experiment definitions
* :mod:`alloybert.data`              alloy-to-text serialisation and datasets
* :mod:`alloybert.models`            the RoBERTa encoder plus swappable heads
* :mod:`alloybert.training`          epoch loops and the :class:`Trainer`
* :mod:`alloybert.evaluation`        the NumPy metric suite and report writers
* :mod:`alloybert.baselines`         shallow models scored on the same metrics
* :mod:`alloybert.interpretability`  token attribution for a single prediction
"""

__version__ = "1.0.0"
__author__ = "Prem Kumar"

__all__ = ["__version__", "__author__"]
