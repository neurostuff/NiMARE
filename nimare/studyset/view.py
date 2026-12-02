"""A view: which analyses, which foci, and the execution context.

A view is ``(store, analysis index, point mask, context)`` and nothing else.
Narrowing is index arithmetic, so it never touches the data columns.

Two selection levels rather than one, because they are both real: estimators
select *analyses*, while :class:`~nimare.diagnostics.FocusFilter` selects *foci*
and keeps every analysis.

The context -- target space, masker, base path -- lives here rather than on the
store because it is not a property of the data. The same studyset is the same
studyset whichever template you analyse it in.
"""

from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from typing import Optional

import numpy as np

from nimare.studyset import layout
from nimare.studyset.columns import join_names, missing_names, sorted_ranges
from nimare.studyset.store import derived
from nimare.utils import _get_voxel_values

__all__ = ["Context", "View"]


@functools.lru_cache(maxsize=None)
def _default_masker(target):
    from nimare.utils import get_masker, get_template

    return get_masker(get_template(target, mask="brain"))


@dataclass(frozen=True)
class Context:
    """Execution setup: not data, so it lives on the view."""

    space: Optional[str] = None
    masker: Optional[object] = None
    basepath: Optional[str] = None

    def resolved_masker(self):
        """Return the caller's masker, or the cached default for ``space``.

        Accepts whatever ``get_masker`` accepts -- an image, a path, or a masker
        -- so a caller passing ``mask=get_template(...)`` gets a masker back.
        """
        if self.masker is not None:
            from nimare.utils import get_masker

            return get_masker(self.masker)
        if not isinstance(self.space, str):
            return None
        return _default_masker(self.space)

    def with_(self, **changes):
        """Return a context with the named fields replaced.

        Explicit ``None`` clears a field: reading a studyset with ``space=None``
        is how you ask for its raw coordinates.
        """
        return dataclasses.replace(self, **changes)


class View:
    """A selection of analyses over one immutable store."""

    __slots__ = ("store", "index", "point_mask", "context", "_cache")

    def __init__(self, store, index=None, point_mask=None, context=None):
        self.store = store
        self.index = (
            np.arange(store.n_analyses, dtype=np.int64)
            if index is None
            else np.asarray(index, dtype=np.int64)
        )
        self.point_mask = point_mask
        self.context = context if context is not None else Context()
        self._cache = {}

    # ------------------------------------------------------------- identity
    def __len__(self):
        """Return the number of selected analyses."""
        return len(self.index)

    def __repr__(self):  # pragma: no cover - debugging aid
        """Return a debugging representation naming the selection size."""
        return f"<View {len(self)}/{self.store.n_analyses} analyses>"

    @property
    def keys(self):
        """The full ``study-analysis`` ids of the selected analyses."""
        got = self._cache.get("keys")
        if got is None:
            got = self.store.analysis_full_key[self.index]
            self._cache["keys"] = got
        return got

    @property
    def short_keys(self):
        """The analysis ids the selected analyses declare, without their study."""
        got = self._cache.get("short_keys")
        if got is None:
            got = self.store.analysis_key[self.index]
            self._cache["short_keys"] = got
        return got

    @property
    def study_rows(self):
        """Store rows of the selected analyses' studies, in :attr:`study_keys` order."""
        got = self._cache.get("study_rows")
        if got is None:
            store = self.store
            rows = np.unique(store.study_idx[self.index])
            got = rows[np.argsort(store.study_key[rows], kind="stable")]
            got.flags.writeable = False
            self._cache["study_rows"] = got
        return got

    @property
    def study_keys(self):
        """Unique study ids of the selected analyses."""
        got = self._cache.get("study_keys")
        if got is None:
            got = self.store.study_key[self.study_rows]
            self._cache["study_keys"] = got
        return got

    def position_of_row(self):
        """Store analysis row -> position in this selection, ``-1`` where absent.

        Memoised against the view, because every block build wants it.
        """
        got = self._cache.get("position_of_row")
        if got is None:
            got = np.full(self.store.n_analyses, -1, dtype=np.int64)
            got[self.index] = np.arange(len(self.index))
            got.flags.writeable = False
            self._cache["position_of_row"] = got
        return got

    def analysis_flags(self):
        """Per-store-row ``1``/``0`` for the analyses kept, or ``None`` for all of them.

        One byte per analysis, memoised, because the reader is a nested walk
        asking one row at a time. A ``bytes`` index is a C-level lookup.
        ``None`` says this view narrows nothing, so the walk can skip
        the lookup entirely.
        """
        if "analysis_flags" not in self._cache:
            kept = self.position_of_row() >= 0
            self._cache["analysis_flags"] = None if kept.all() else kept.view(np.uint8).tobytes()
        return self._cache["analysis_flags"]

    def point_flags(self):
        """Per-store-row ``1``/``0`` for the foci kept, or ``None`` for all of them."""
        if "point_flags" not in self._cache:
            mask = self.point_mask
            if mask is not None:
                mask = np.ascontiguousarray(np.asarray(mask, dtype=bool))
            self._cache["point_flags"] = (
                None if mask is None or mask.all() else mask.view(np.uint8).tobytes()
            )
        return self._cache["point_flags"]

    def row_of_key(self):
        """``{full analysis id: position in this selection}``, memoised."""
        got = self._cache.get("row_of_key")
        if got is None:
            got = {str(key): i for i, key in enumerate(self.keys)}
            self._cache["row_of_key"] = got
        return got

    # ------------------------------------------------------------ narrowing
    def select(self, mask_or_positions):
        """Narrow to a subset of the selected analyses. O(k)."""
        idx = np.asarray(mask_or_positions)
        if idx.dtype == bool:
            idx = self.index[idx]
        return View(self.store, idx, self.point_mask, self.context)

    def select_keys(self, keys, *, allow_short=True, strict=True):
        """Narrow to the named analyses, by full id or short analysis id.

        Parameters
        ----------
        keys : :obj:`str` or array_like of :obj:`str`
            Analysis ids, each a full ``"<study id>-<analysis id>"`` id or the
            analysis id on its own.
        allow_short : :obj:`bool`, default=True
            Whether an analysis id on its own may be matched.
        strict : :obj:`bool`, default=True
            Whether to raise on an id matching no analysis in this selection.

        Raises
        ------
        :obj:`ValueError`
            If ``strict`` and any id matches nothing. The error names them.
        """
        requested = [str(k) for k in np.atleast_1d(keys)]
        wanted = np.unique(np.asarray(requested, dtype=str))
        rows = _resolve_key_rows(self.store, wanted, allow_short=allow_short)
        keep = np.isin(self.index, rows)
        if strict:
            self._require_keys(requested, self.index[keep], allow_short=allow_short)
        return self.select(keep)

    def _require_keys(self, requested, rows, *, allow_short=True):
        """Raise unless every requested id names one of ``rows``."""
        store = self.store
        present = set(store.analysis_full_key[rows].astype(str).tolist())
        if allow_short:
            present.update(store.analysis_key[rows].astype(str).tolist())
        missing = missing_names(requested, present)
        if missing:
            raise ValueError(
                f"No analysis in this studyset matches: {join_names(missing)}. Analyses are "
                "matched on their full '<study id>-<analysis id>' id, which Studyset.ids "
                "lists, or on the analysis id alone."
            )

    def drop_keys(self, keys):
        """Narrow to everything except the named analyses.

        An id matching nothing is not an error: it is absent from the result
        either way.
        """
        wanted = np.unique(np.asarray([str(k) for k in np.atleast_1d(keys)], dtype=str))
        rows = _resolve_key_rows(self.store, wanted, allow_short=True)
        return self.select(~np.isin(self.index, rows))

    def select_studies(self, study_keys, *, exclude=False, strict=True):
        """Narrow by parent study.

        ``strict`` raises on a study id with no analyses in this selection. It
        does not apply to ``exclude``, for the reason given on :meth:`drop_keys`.
        """
        store = self.store
        requested = [str(k) for k in np.atleast_1d(study_keys)]
        wanted = np.asarray(requested, dtype=str)
        hit = np.isin(store.study_key.astype(str), wanted)
        per_analysis = hit[store.study_idx[self.index]]
        if strict and not exclude:
            rows = self.index[per_analysis]
            present = set(store.study_key[store.study_idx[rows]].astype(str).tolist())
            missing = missing_names(requested, present)
            if missing:
                raise ValueError(
                    f"No study in this studyset matches: {join_names(missing)}. Studies are "
                    "matched on their own id, which Studyset.study_ids lists."
                )
        return self.select(~per_analysis if exclude else per_analysis)

    def select_points(self, mask):
        """Narrow to a subset of foci, keeping every analysis.

        ``mask`` is aligned to the store's foci, not to the foci this view can
        already see, because that is what a point-level predicate is computed
        over -- :meth:`points_in_mask` and :meth:`points_near` both return one.
        """
        mask = np.asarray(mask, dtype=bool)
        if len(mask) != self.store.n_points:
            raise ValueError(
                f"point mask has length {len(mask)}, expected one entry per focus in the "
                f"studyset ({self.store.n_points}). A point mask is aligned to the studyset's "
                "foci, not to the subset a previous selection kept."
            )
        combined = mask if self.point_mask is None else (mask & self.point_mask)
        return View(self.store, self.index, combined, self.context)

    def with_context(self, **changes):
        """Return a view with different execution context. No data is touched."""
        return View(self.store, self.index, self.point_mask, self.context.with_(**changes))

    # --------------------------------------------------------------- blocks
    def coordinate_block(self):
        """Foci for the selection, grouped by analysis."""
        from nimare.studyset.blocks import CoordinateBlock

        got = self._cache.get("coordinates")
        if got is None:
            store = self.store
            xyz, space, space_dict = layout.harmonized_coordinates(store, self.context.space)
            p_idx, offsets = layout.ranges_to_indices(
                store.point_offsets[self.index], store.point_offsets[self.index + 1]
            )
            if self.point_mask is not None:
                keep = self.point_mask[p_idx]
                counts = layout.sizes_from_offsets(offsets)
                groups = np.repeat(np.arange(len(counts)), counts)
                p_idx = p_idx[keep]
                offsets = np.concatenate(
                    ([0], np.cumsum(np.bincount(groups[keep], minlength=len(counts))))
                )
            got = CoordinateBlock(
                xyz=xyz[p_idx],
                offsets=offsets,
                group_keys=self.keys,
                space=space[p_idx],
                space_categories=list(space_dict.categories),
                point_rows=p_idx,
            )
            self._cache["coordinates"] = got
        return got

    def image_block(self, imtype, *, policy="all"):
        """Return the images of one type for the selection."""
        from nimare.studyset.blocks import image_block

        return image_block(self, imtype, policy=policy)

    def label_block(self, annotation=None):
        """Return the annotation matrix for the selection."""
        from nimare.studyset.blocks import label_block

        return label_block(self, annotation)

    def text_block(self, field="abstract"):
        """Return one text field for the selection."""
        from nimare.studyset.blocks import text_block

        return text_block(self, field)

    # ---------------------------------------------------- spatial questions
    def points_in_mask(self, mask_data, affine):
        """Point-level boolean for foci inside an image mask.

        Uses the coordinates in the context's space: a Talairach focus and its
        MNI projection are not the same voxel.

        Rounds to the nearest voxel, matching :func:`nimare.utils.mm2vox`, so that this and
        :class:`~nimare.diagnostics.FocusFilter` agree on which foci a mask contains.
        """
        xyz, _, _ = layout.harmonized_coordinates(self.store, self.context.space)
        inv = np.linalg.inv(affine)
        ijk = np.round(xyz @ inv[:3, :3].T + inv[:3, 3])
        values, in_bounds = _get_voxel_values(mask_data, ijk)
        return (values > 0) & in_bounds

    def points_near(self, xyz, radius):
        """Point-level boolean for foci within ``radius`` mm of any of ``xyz``."""
        from scipy.spatial.distance import cdist

        coords, _, _ = layout.harmonized_coordinates(self.store, self.context.space)
        if not len(coords):
            return np.zeros(0, dtype=bool)
        query = np.atleast_2d(np.asarray(xyz, dtype=float))
        return (cdist(query, coords) <= radius).any(axis=0)

    def analyses_with_points(self, point_bool):
        """Analyses with at least one flagged focus, as a view.

        Counted with ``bincount`` over the point-to-analysis column rather than
        ``add.reduceat`` over the offsets: ``reduceat`` returns the element *at*
        the index when two offsets coincide, so analyses with no foci came back
        as hits.
        """
        store = self.store
        if store.n_points == 0:
            return self.select(np.zeros(len(self.index), dtype=bool))
        parents = layout.point_parents(store)
        flagged = np.asarray(point_bool, dtype=bool)
        hits = np.bincount(parents[flagged].astype(np.int64), minlength=store.n_analyses) > 0
        return self.select(hits[self.index])

    # ---------------------------------------------------- pandas conversion
    def frame(self, name):
        """Return a memoised pandas frame. Compatibility surface, not a hot path."""
        got = self._cache.get(("frame", name))
        if got is None:
            from nimare.studyset import frames as _frames

            got = getattr(_frames, name)(self)
            self._cache[("frame", name)] = got
        # A shallow copy, so one caller's edit is not the next caller's read.
        return got.copy(deep=False)

    # ------------------------------------------------- requirement handling
    def resolve(self, requirements, drop_invalid=True):
        """Intersect each requirement's validity, then resolve against the result.

        Returns ``(narrowed view, {name: block})``. Because the narrowing
        produces a view, every block is aligned to the same analyses by
        construction -- there is no parallel-list bookkeeping to get wrong.
        """
        requirements = tuple(requirements)
        valid = np.ones(len(self.index), dtype=bool)
        unsatisfied = []
        for requirement in requirements:
            ok = requirement.validity(self)
            if len(self.index) and not ok.any():
                unsatisfied.append(requirement)
            valid &= ok
        if unsatisfied:
            # Nothing satisfies these at all, which is a different problem from
            # some analyses lacking data: the request cannot be served.
            names = ", ".join(repr(r.name) for r in unsatisfied)
            raise ValueError(
                f"The collection has no data for {names}. Check the requested "
                "image type, metadata field or annotation."
            )
        if not valid.all():
            if not drop_invalid:
                missing = int((~valid).sum())
                raise ValueError(
                    f"{missing} of {len(valid)} analyses lack required data; pass "
                    "drop_invalid=True to analyse the rest"
                )
            narrowed = self.select(valid)
        else:
            narrowed = self
        blocks = {r.name: r.resolve(narrowed) for r in requirements}
        return narrowed, blocks


def _resolve_key_rows(store, wanted, *, allow_short=True):
    """Every row whose full id -- or declared analysis id -- is in ``wanted``.

    NIMADS does not require an analysis id to be unique across studies, so a
    short id can name several rows and all of them are returned.
    """
    cache = derived(store)
    rows = []
    kinds = ("full", "short") if allow_short else ("full",)
    for kind in kinds:
        key = ("sorted_keys", kind)
        got = cache.get(key)
        if got is None:
            source = store.analysis_full_key if kind == "full" else store.analysis_key
            keys = source.astype(str)
            order = np.argsort(keys, kind="stable")
            got = (keys[order], order)
            cache[key] = got
        keys, order = got
        if not len(keys):
            continue
        positions, _ = layout.ranges_to_indices(*sorted_ranges(keys, wanted))
        rows.append(order[positions])
    if not rows:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(rows))
