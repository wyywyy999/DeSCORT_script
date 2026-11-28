# Tutorial Result Figures

This directory collects figures displayed in `tutorials/*/README.md` and their provenance. Subdirectories follow the tutorial number / example dataset layout. Repository-relative image paths support both local and GitHub browsing.

```text
result/
├── README.md
└── 07_biological/
    └── A549_DMEM/
        ├── README.md
        ├── manifest.json
        ├── pathway_umap.png
        ├── corum_similarity.png
        ├── embedding_clusters.png
        └── cluster3_enrichment.png
```

| Available example | Tutorial | Image directory |
|---|---|---|
| A549 DMEM biological interpretation | [07_biological](../tutorials/07_biological/README.md) | [07_biological/A549_DMEM](07_biological/A549_DMEM/README.md) |

When adding figures for other tutorials, use `result/<tutorial_directory>/<example_dataset>/` and record image provenance. Add examples only when actual images exist; do not use empty files as results.

Reference an image from `tutorials/07_biological/README.md` as follows:

```markdown
![A549 pathway UMAP](../../result/07_biological/A549_DMEM/pathway_umap.png)
```

Each tutorial's commands determine the default output location for a complete analysis. The current A549 example writes to `outputs/07_biological/A549_DMEM/`. This directory retains copies for documentation and does not update automatically when an analysis is rerun. Update provenance records when copying new figures.

Git ignore rules allow PNG, JPEG, SVG, PDF, Markdown, and JSON files in this directory. Data, weights, and logs remain subject to the existing ignore rules.
