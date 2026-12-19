"""Elsewhere machine-learning package.

Sub-packages
------------
geo         Earth geometry shared by training, evaluation and the app:
            Haversine distance, geocell (quadtree) construction, coordinate utils.
features    Embedding extraction from pretrained backbones and the on-disk cache.
datasets    PyTorch datasets / loaders over the OSV-5M subset.
models      Prediction heads (geocell classifier, regression, retrieval index).
training    Training loops and experiment bookkeeping.
evaluation  Geographic metrics (km error, accuracy at thresholds, country accuracy).
inference   Loading a trained model and predicting on a single image.
"""
