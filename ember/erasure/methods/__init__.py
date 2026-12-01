"""Per-method plug-ins. Importing this package registers every method.

Each module calls :func:`base.register` at import time, so by the time this
``__init__`` is loaded the :data:`base.REGISTRY` dict is populated.
"""
from ember.erasure.methods import base
from ember.erasure.methods import snmf
from ember.erasure.methods import rmu
from ember.erasure.methods import crisp
from ember.erasure.methods import ember
from ember.erasure.methods import pisces
from ember.erasure.methods import elm
from ember.erasure.methods import npo_rt

# Importing the method modules registers them; __all__ marks the imports as used.
__all__ = ["base", "snmf", "rmu", "crisp", "ember", "pisces", "elm", "npo_rt"]
