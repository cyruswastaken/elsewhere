"""Tests for retrieval, the hybrid predictor and the classifier head (synthetic data)."""

import numpy as np
import torch

from ml.models.heads import CellClassifier
from ml.models.hybrid import hybrid_predict
from ml.models.retrieval import KNNGeolocator
from ml.training.data import l2_normalise


def _toy_database():
    # Three well-separated "places", each with its own embedding direction.
    rng = np.random.default_rng(0)
    centres = np.eye(3, 8, dtype=np.float32)
    x = np.vstack([centres[i] + 0.05 * rng.standard_normal((20, 8)).astype(np.float32) for i in range(3)])
    lat = np.repeat([48.85, -33.87, 40.71], 20) + rng.normal(0, 0.01, 60)
    lon = np.repeat([2.35, 151.21, -74.0], 20) + rng.normal(0, 0.01, 60)
    country = np.repeat(np.array(["FR", "AU", "US"], dtype=object), 20)
    return l2_normalise(x), lat, lon, country, centres


def test_knn_finds_the_right_place():
    x, lat, lon, country, centres = _toy_database()
    knn = KNNGeolocator(x, lat, lon, country, device="cpu")
    res = knn.predict(l2_normalise(centres), k=1)
    assert list(res.country) == ["FR", "AU", "US"]


def test_knn_vote_ignores_a_single_outlier():
    x, lat, lon, country, centres = _toy_database()
    # Plant one look-alike of "FR" images that is labelled in Australia.
    x = np.vstack([x, l2_normalise(centres[:1])])
    lat, lon = np.append(lat, -33.87), np.append(lon, 151.21)
    country = np.append(country, "AU")
    knn = KNNGeolocator(x, lat, lon, country, device="cpu")
    q = l2_normalise(centres[:1])
    assert knn.predict(q, k=1).country[0] == "AU"                      # nearest neighbour is fooled
    assert knn.predict(q, k=15, method="vote", temperature=1.0).country[0] == "FR"  # the vote is not


def test_classifier_head_shapes_and_normalisation():
    model = CellClassifier(dim=8, num_classes=5, hidden=16, dropout=0.1)
    model.set_normalisation(torch.zeros(8), torch.ones(8) * 2)
    out = model(torch.randn(4, 8))
    assert out.shape == (4, 5)
    assert torch.allclose(model.std, torch.full((8,), 2.0))


def test_hybrid_uses_classifier_to_reject_look_alikes():
    x, lat, lon, country, centres = _toy_database()
    x = np.vstack([x, l2_normalise(centres[:1])])            # perfect look-alike, but in Australia (cell 1)
    lat, lon = np.append(lat, -33.87), np.append(lon, 151.21)
    country = np.append(country, "AU")
    train_cells = np.array([0] * 20 + [1] * 20 + [2] * 20 + [1])
    knn = KNNGeolocator(x, lat, lon, country, device="cpu")

    class ConfidentFR(torch.nn.Module):  # a "classifier" that is sure the image is in cell 0
        def forward(self, q):
            return torch.tensor([[10.0, -10.0, -10.0]]).repeat(len(q), 1)

    res = hybrid_predict(ConfidentFR(), knn, train_cells, l2_normalise(centres[:1]), "cpu", k=10)
    assert res.country[0] == "FR"


def _identity(x):
    return x


def test_crop_top_keeps_upper_part_and_pickles():
    import pickle

    from PIL import Image

    from ml.features.backbones import CropTopThen

    im = Image.new("RGB", (800, 512))
    im.paste((255, 0, 0), (0, 384, 800, 512))      # red "bonnet" in the bottom 25%
    crop = pickle.loads(pickle.dumps(CropTopThen(0.75, _identity)))  # must survive DataLoader workers
    out = crop(im)
    assert out.size == (800, 384)
    assert out.getpixel((400, 383)) != (255, 0, 0)


def test_soft_targets_peak_at_nearest_cell():
    from ml.geo.distance import latlon_to_xyz
    from ml.training.finetune import soft_targets

    centroids = torch.from_numpy(latlon_to_xyz([48.85, -33.87, 40.71], [2.35, 151.21, -74.0])).float()
    t = soft_targets(torch.tensor([48.9]), torch.tensor([2.3]), centroids, tau_km=40.0)
    assert torch.allclose(t.sum(1), torch.ones(1))
    assert t.argmax().item() == 0 and t[0, 0] > 0.99
