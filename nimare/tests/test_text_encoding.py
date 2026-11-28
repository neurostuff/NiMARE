"""Test that text files are read and written as UTF-8 whatever the platform's locale.

On Windows, ``open()`` without an ``encoding`` uses the locale code page (usually
cp1252), so UTF-8 files come back garbled or fail to decode (see #1198). The tests
below make the modules under test default to cp1252, so they fail on any platform
if an explicit ``encoding`` goes missing.
"""

import builtins
import importlib
import json

import pytest

from nimare.studyset import Studyset

# "Ł" is UTF-8 0xC5 0x81; 0x81 is undefined in cp1252, so a cp1252 read fails.
# "é" is a single cp1252 byte, so a cp1252 write is not valid UTF-8.
NON_CP1252 = "Łukasz Kowalski, Müller JL"
SALO_COAUTHOR = "Alexandre Pérez"


def _cp1252_open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
    """Mimic ``open()`` on a Windows machine with a cp1252 locale."""
    if "b" not in mode and encoding is None:
        encoding = "cp1252"
    return builtins.open(file, mode, buffering, encoding, *args, **kwargs)


@pytest.fixture
def windows_locale(monkeypatch):
    """Make ``open()`` default to cp1252 inside the given NiMARE modules."""

    def patch(*module_names):
        for name in module_names:
            monkeypatch.setattr(importlib.import_module(name), "open", _cp1252_open, raising=False)

    return patch


def test_nimads_file_with_non_cp1252_text_loads(windows_locale, example_nimads_studyset, tmp_path):
    """A UTF-8 NIMADS file keeps its non-ASCII author names."""
    windows_locale("nimare.studyset.io.nimads")
    example_nimads_studyset["studies"][0]["authors"] = NON_CP1252
    path = tmp_path / "studyset.json"
    path.write_text(json.dumps(example_nimads_studyset, ensure_ascii=False), encoding="utf-8")

    studyset = Studyset(str(path))

    assert NON_CP1252 in {study.authors for study in studyset.studies}


def test_parquet_manifest_with_non_cp1252_name_loads(
    windows_locale, example_nimads_studyset, tmp_path
):
    """A parquet release whose UTF-8 manifest has a non-ASCII name loads intact."""
    pytest.importorskip("pyarrow")
    windows_locale("nimare.studyset.io.parquet")
    directory = tmp_path / "release"
    Studyset(example_nimads_studyset).to_parquet(str(directory))
    manifest_path = directory / "studyset.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["name"] = NON_CP1252
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    studyset = Studyset.from_parquet(directory)

    assert studyset.name == NON_CP1252


def test_packaged_references_keep_accents(windows_locale):
    """The packaged BibTeX file is decoded as UTF-8."""
    from nimare.utils import _bibtex_reference_list

    windows_locale("nimare.utils")
    _bibtex_reference_list.cache_clear()
    try:
        entries = _bibtex_reference_list()
    finally:
        _bibtex_reference_list.cache_clear()

    salo = next(entry for entry in entries if entry.startswith("@article{Salo2023"))
    assert SALO_COAUTHOR in salo


def test_contrast_workflow_writes_utf8_outputs(windows_locale, tmp_path):
    """The contrast workflow writes the boilerplate and references as UTF-8."""
    from nimare.workflows.cbma import ContrastWorkflow

    windows_locale("nimare.workflows.cbma")

    class _Result:
        description_ = f"Analyses were run with NiMARE ({SALO_COAUTHOR} et al.)."
        bibtex_ = f"@article{{Salo2023, author = {{{SALO_COAUTHOR}}}}}"

        def save_maps(self, output_dir):
            pass

        def save_tables(self, output_dir):
            pass

    workflow = ContrastWorkflow.__new__(ContrastWorkflow)
    workflow.output_dir = str(tmp_path)
    workflow._save_result(_Result())

    for filename in ("boilerplate.txt", "references.bib"):
        text = (tmp_path / filename).read_text(encoding="utf-8")
        assert SALO_COAUTHOR in text


def test_ibma_workflow_writes_utf8_references(windows_locale, testdata_ibma, tmp_path):
    """Workflow outputs, which cite NiMARE itself, decode as UTF-8."""
    from nimare.meta.ibma import Stouffers
    from nimare.workflows import IBMAWorkflow

    # Only the writer: a cp1252 read followed by a cp1252 write turns "é" into "Ã©" and
    # back into valid UTF-8, which would hide the bug. The read has its own test above.
    windows_locale("nimare.workflows.base")

    result = IBMAWorkflow(estimator=Stouffers, corrector="fdr", output_dir=str(tmp_path)).fit(
        testdata_ibma
    )

    references = (tmp_path / "references.bib").read_text(encoding="utf-8")
    assert SALO_COAUTHOR in references
    assert references == result.bibtex_
    boilerplate = (tmp_path / "boilerplate.txt").read_text(encoding="utf-8")
    assert boilerplate
    assert boilerplate == result.description_
