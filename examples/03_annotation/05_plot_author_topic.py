"""

.. _annotations_author_topic:

=========================================
Map labels onto fixed networks
=========================================

Estimate which spatial maps (for example, intrinsic connectivity networks) the peaks of each
label fall in, with an author-topic model whose components are held fixed.

Each analysis's labels (here, cognitive constructs) are its "authors". Every peak is
attributed to one of the analysis's authors, then to one of the maps. The model estimates
P(map | label) and reports enrichment, P(map | label) / P(map), with bootstrap intervals over
studies.

This example simulates a small literature so that the right answer is known. In practice,
``maps`` would be a network template (such as the 105 NeuroMark networks) and the labels would
come from an annotation of a large Studyset.
"""

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nilearn import plotting

from nimare.annotate import AuthorTopicModel
from nimare.nimads import Studyset
from nimare.utils import get_template

###############################################################################
# Three simulated networks
# -----------------------------------------------------------------------------
# Each network is a pair of bilateral Gaussian blobs, in z units.
template = get_template("mni152_2mm", mask="brain")
ijk = np.argwhere(template.get_fdata() > 0)
xyz = nib.affines.apply_affine(template.affine, ijk)
centers = {
    "frontoparietal": [(-40, 20, 30), (40, 20, 30), (-36, -56, 44), (36, -56, 44)],
    "cingulo-opercular": [(-34, 18, 2), (34, 18, 2), (0, 18, 40)],
    "visual": [(-20, -90, 0), (20, -90, 0)],
}
data = np.zeros(template.shape + (len(centers),))
for k, blobs in enumerate(centers.values()):
    z = sum(6 * np.exp(-((xyz - c) ** 2).sum(1) / (2 * 10.0**2)) for c in blobs) - 1
    data[tuple(ijk.T) + (k,)] = z
maps = nib.Nifti1Image(data, template.affine)
plotting.plot_prob_atlas(maps, title="Simulated networks", colorbar=False)

###############################################################################
# A simulated literature
# -----------------------------------------------------------------------------
# Working memory peaks fall mostly in the frontoparietal network, response inhibition peaks
# mostly in the cingulo-opercular network, and visual stimuli (a nuisance label) put peaks in
# the visual network whatever the construct. "Interference control" is studied rarely.
truth = {  # P(network | author) over the three networks and a flat component
    "working memory": [0.75, 0.10, 0.05, 0.10],
    "response inhibition": [0.10, 0.75, 0.05, 0.10],
    "interference control": [0.20, 0.65, 0.05, 0.10],
    "visual": [0.05, 0.05, 0.85, 0.05],
}
g = np.maximum(data[tuple(ijk.T)].T, 0) ** 2
beta = np.vstack([g / g.sum(1, keepdims=True), np.full(len(xyz), 1 / len(xyz))])

rng = np.random.default_rng(0)
studies, notes = [], []
for s in range(120):
    analyses = []
    for a in range(2):
        construct = ["working memory", "response inhibition"][(s + a) % 2]
        if s < 4 and a == 0:
            construct = "interference control"
        visual = s % 3 == 0
        authors = [construct] + (["visual"] if visual else [])
        peaks = []
        for _ in range(rng.integers(5, 20)):
            k = rng.choice(4, p=truth[authors[rng.integers(len(authors))]])
            peaks.append(xyz[rng.choice(len(xyz), p=beta[k])])
        aid = f"study{s}-{a}"
        analyses.append(
            {
                "id": aid,
                "name": construct,
                "points": [{"coordinates": list(p), "space": "MNI"} for p in peaks],
            }
        )
        notes.append(
            {
                "analysis": aid,
                "study": f"study{s}",
                "note": {c: float(c == construct) for c in list(truth)[:3]}
                | {"visual stimuli": float(visual)},
            }
        )
    studies.append({"id": f"study{s}", "name": f"study{s}", "analyses": analyses})

annotation = {
    "id": "labels",
    "name": "labels",
    "note_keys": {k: "number" for k in notes[0]["note"]},
    "notes": notes,
}
studyset = Studyset(
    {"id": "simulated", "name": "simulated", "studies": studies}, annotations=[annotation]
)
studyset.annotations_df.head()

###############################################################################
# Fit the model
# -----------------------------------------------------------------------------
# The constructs are labels; "visual stimuli" is a nuisance author. Both inhibition constructs
# share a parent in the hierarchy, so the rarely studied one borrows strength from the other.
# The parent has no peaks of its own.
model = AuthorTopicModel(
    maps,
    map_labels=list(centers),
    features=list(truth)[:3],
    nuisance=["visual stimuli"],
    hierarchy={
        "response inhibition": ["inhibitory control"],
        "interference control": ["inhibitory control"],
    },
)
model.fit(studyset)
model.theta_[model.authors_["n_studies"] > 0].round(2)

###############################################################################
# Enrichment
# -----------------------------------------------------------------------------
# Enrichment above 1 means a label's peaks fall in a network more often than an average
# labeled peak's do. Because visual stimuli are modeled as a nuisance author, the visual
# network is not attributed to the constructs.
enrichment = model.enrichment()
fig, ax = plt.subplots(figsize=(6, 2.5))
im = ax.imshow(np.log2(enrichment.to_numpy()), cmap="RdBu_r", vmin=-2, vmax=2)
ax.set_xticks(range(enrichment.shape[1]), enrichment.columns, rotation=20)
ax.set_yticks(range(enrichment.shape[0]), enrichment.index)
fig.colorbar(im, label="log2 enrichment")
fig.tight_layout()

###############################################################################
# Bootstrap intervals and assignments
# -----------------------------------------------------------------------------
# Studies are resampled with replacement and the model is refitted from the solution above.
# A label is assigned to a network when its enrichment is at least 1.5 and the lower bound of
# its 95% interval exceeds 1; the assignment is firm when the lower bound is at least 2.
model.bootstrap(n_boot=50, random_state=0)
table = model.assignments()
table[table["assigned"]].round(2)
