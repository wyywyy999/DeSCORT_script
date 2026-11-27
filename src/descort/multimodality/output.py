"""Use the same compact-output policy for biological and cross-modality tutorials."""
from ..biological.output import (
    clean_analysis_outputs, compact_json, figure_stem, qa_directory, set_output_root,
)

__all__ = ['clean_analysis_outputs', 'compact_json', 'figure_stem',
           'qa_directory', 'set_output_root']
