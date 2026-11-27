"""Filter temporal retrieval candidates independently within CRISPR and ORF."""
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["Original_similarity", "Original_rank", "DeSCORT_similarity",
           "DeSCORT_rank", "rank_gain_vs_original"]
MEAN_KEYS = ["compound_name", "predicted_gene", "SMILES"]
PAIR_KEYS = ["target_modality", "compound_id", "predicted_gene"]


def filter_candidate_rows(frame, descort_top_k, original_worse_than,
                          minimum_rank_gain, minimum_time_combinations=3,
                          time_count_mode="at-least"):
    """Apply rank criteria, then count distinct time comparisons per reagent/gene/modality."""
    required = set(PAIR_KEYS + MEAN_KEYS + ["comparison", "compound_period", "genetic_period"]
                   + METRICS[:-1])
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if not 1 <= minimum_time_combinations <= 4 or time_count_mode not in {"at-least", "exact"}:
        raise ValueError("Choose 1..4 required comparisons and at-least or exact mode")
    if descort_top_k < 1 or original_worse_than < 1 or minimum_rank_gain < 0:
        raise ValueError("Invalid rank thresholds")
    work = frame.copy()
    for column in PAIR_KEYS + MEAN_KEYS + ["comparison", "compound_period", "genetic_period"]:
        if work[column].isna().any() or work[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing identity: {column}")
    if not work.target_modality.isin(["crispr", "orf"]).all():
        raise ValueError("Only crispr and orf target modalities are supported")
    if work.duplicated(PAIR_KEYS + ["comparison"]).any():
        raise ValueError("Repeated compound/gene/time comparison would inflate the time evidence")
    if not work.compound_period.isin(["short", "long"]).all() or not work.genetic_period.isin(["short", "long"]).all():
        raise ValueError("Temporal periods must be short or long")
    expected = ("compound_" + work.compound_period + "_vs_"
                + work.target_modality + "_" + work.genetic_period)
    if not work.comparison.eq(expected).all():
        raise ValueError("Comparison names disagree with their modality/time columns")
    if work.groupby("compound_id")[["compound_name", "SMILES"]].nunique().gt(1).any().any():
        raise ValueError("One compound ID has inconsistent names or structures")
    for column in METRICS[:-1]:
        work[column] = pd.to_numeric(work[column], errors="raise")
        if not np.isfinite(work[column]).all():
            raise ValueError(f"Nonfinite metric: {column}")
    for column in ["Original_rank", "DeSCORT_rank"]:
        if work[column].lt(1).any() or work[column].mod(1).ne(0).any():
            raise ValueError(f"Ranks must be positive integers: {column}")
    work["rank_gain_vs_original"] = work.Original_rank - work.DeSCORT_rank
    passed = ((work.DeSCORT_rank <= descort_top_k)
              & (work.Original_rank > original_worse_than)
              & (work.rank_gain_vs_original >= minimum_rank_gain))
    work = work.loc[passed].copy()
    work["passes_exploratory_rule"] = True
    work["n_time_combinations_passing"] = work.groupby(PAIR_KEYS).comparison.transform("nunique")
    eligible = (work.n_time_combinations_passing.ge(minimum_time_combinations)
                if time_count_mode == "at-least"
                else work.n_time_combinations_passing.eq(minimum_time_combinations))
    retained = work.loc[eligible].copy()
    structure_columns = [column for column in ["SMILES", "InChIKey"] if column in retained]
    retained = retained[[column for column in retained if column not in structure_columns] + structure_columns]
    return retained, int(passed.sum())


def mean_candidates(frame):
    """Average retained passing rows by the three requested keys within one modality."""
    if frame.target_modality.nunique() > 1:
        raise ValueError("CRISPR and ORF must be summarized separately")
    groups = frame.groupby(MEAN_KEYS, sort=True, dropna=False)
    result = groups[METRICS].mean().reset_index()
    detail = groups.agg(
        n_rows_averaged=("comparison", "size"),
        n_compound_ids=("compound_id", "nunique"),
        compound_ids=("compound_id", lambda x: "|".join(sorted(set(x)))),
        n_time_combinations=("comparison", "nunique"),
        min_passing_combinations_per_id=("n_time_combinations_passing", "min"),
        max_passing_combinations_per_id=("n_time_combinations_passing", "max"),
        time_combinations=("comparison", lambda x: "|".join(sorted(set(x)))),
    ).reset_index()
    result = result.merge(detail, on=MEAN_KEYS, how="left", validate="one_to_one")
    if "annotated_targets" in frame:
        annotations = groups.annotated_targets.agg(
            lambda x: "|".join(sorted({value for text in x.dropna().astype(str)
                                      for value in text.split("|") if value}))).reset_index()
        result = result.merge(annotations, on=MEAN_KEYS, validate="one_to_one")
    if "InChIKey" in frame:
        if groups.InChIKey.nunique().gt(1).any():
            raise ValueError("One mean group has conflicting InChIKeys")
        keys = groups.InChIKey.first().reset_index()
        result = result.merge(keys, on=MEAN_KEYS, validate="one_to_one")
    result = result.sort_values(["DeSCORT_rank", "rank_gain_vs_original", "compound_name", "predicted_gene"],
                                ascending=[True, False, True, True]).reset_index(drop=True)
    structure_columns = [column for column in ["SMILES", "InChIKey"] if column in result]
    return result[[column for column in result if column not in structure_columns] + structure_columns]


def run_candidate_filter(args):
    """Save independent mean tables and passing time-row evidence for both modalities."""
    data = pd.read_csv(args.input)
    if "annotated_pair" in data:
        flags = data.annotated_pair.astype(str).str.lower()
        if not flags.eq("false").all():
            raise ValueError("The input must contain class-B unannotated candidates only")
    retained, n_rank_pass = filter_candidate_rows(
        data, args.descort_top_k, args.original_worse_than, args.minimum_rank_gain,
        args.minimum_time_combinations, args.time_count_mode)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for modality in ["crispr", "orf"]:
        part = retained.loc[retained.target_modality.eq(modality)].copy()
        means = mean_candidates(part)
        means.to_csv(output / f"B_{modality}_candidate_means.csv", index=False, encoding="utf-8-sig")
        part.to_csv(output / f"B_{modality}_passing_time_rows.csv", index=False, encoding="utf-8-sig")
        summary = dict(target_modality=modality,
            n_input_rows=int(data.target_modality.eq(modality).sum()),
            n_retained_time_rows=len(part),
            n_retained_compound_gene_pairs=len(part[["compound_id", "predicted_gene"]].drop_duplicates()),
            n_compound_ids=part.compound_id.nunique(), n_mean_groups=len(means),
            n_exactly_3=int(part.loc[part.n_time_combinations_passing.eq(3),
                                    ["compound_id", "predicted_gene"]].drop_duplicates().shape[0]),
            n_exactly_4=int(part.loc[part.n_time_combinations_passing.eq(4),
                                    ["compound_id", "predicted_gene"]].drop_duplicates().shape[0]),
            descort_top_k=args.descort_top_k, original_worse_than=args.original_worse_than,
            minimum_rank_gain=args.minimum_rank_gain,
            minimum_time_combinations=args.minimum_time_combinations,
            time_count_mode=args.time_count_mode)
        summaries.append(summary)
        print(f"{modality}: {summary['n_retained_compound_gene_pairs']} retained reagent-gene pairs; "
              f"{len(part)} passing time rows; {len(means)} mean groups", flush=True)
    pd.DataFrame(summaries).to_csv(output / "filter_summary.csv", index=False)
    print(f"Rank thresholds passed: {n_rank_pass}/{len(data)} input rows. Output: {output}", flush=True)
    return pd.DataFrame(summaries)
