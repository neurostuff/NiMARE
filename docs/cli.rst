Command Line Interface
========================

NiMARE provides several workflows as command-line interfaces, including ALE
meta-analysis, meta-analytic coactivation modeling (MACM) analysis,
and contrast map meta-analysis.
Each workflow should generate a boilerplate paragraph with details about the
workflow and citations that can be used in a manuscript.

To use NiMARE from the command line, open a terminal window and type:

.. code-block:: bash

	nimare --help

This will print the instructions for using the command line interface in your
command line.

.. argparse::
   :ref: nimare.cli._get_parser
   :prog: nimare
   :func: _get_parser

Converting Neurosynth files
---------------------------

Pass the coordinates and metadata TSV files followed by the output JSON path:

.. code-block:: bash

   nimare neurosynth2nimare coordinates.tsv.gz metadata.tsv.gz output.json

To include annotations, pass the feature matrix and its vocabulary together:

.. code-block:: bash

   nimare neurosynth2nimare coordinates.tsv.gz metadata.tsv.gz output.json \
       --annotations \
       data-neurosynth_version-7_vocab-terms_source-abstract_type-tfidf_features.npz vocabulary.txt

The feature filename must contain the Neurosynth vocabulary, source, and type
identifiers. The metadata rows must be in the same order as the feature matrix.
