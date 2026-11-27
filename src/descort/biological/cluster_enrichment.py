"""Standalone cluster enrichment selection and plotting from saved cluster results."""
from pathlib import Path
import argparse
import logging
import re

import matplotlib as mpl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import TUTORIAL_DIR, export
from .output import qa_directory
from .audit_panel_alignment import require_matplotlib_panel_alignment


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--enrichment-file', type=Path, default=TUTORIAL_DIR/'result/03_de_cluster/hit_10_cluster/results/cluster_pathway_complex_enrichment.csv')
    p.add_argument('--output-dir', type=Path, default=TUTORIAL_DIR/'result/04_cluster_enrichment')
    p.add_argument('--cluster', '--enrichment-cluster', dest='cluster', type=int, nargs='+', default=[3],
                   help='One or more cluster IDs separated by spaces')
    p.add_argument('--fdr', '--enrichment-fdr', dest='fdr', type=float, default=.05)
    p.add_argument('--figure-formats', nargs='+', type=str.lower, choices=['png','pdf','svg'], default=['pdf','svg','png'])
    p.add_argument('--png-dpi', type=int, default=400)
    p.add_argument('--top-n', type=int, default=10, help='Maximum terms to display, ranked by ascending raw P value')
    p.add_argument('--p-value-mode', choices=['raw', 'adjusted'], default='raw',
                   help='Use raw P values or existing database-wise BH-adjusted P values for selection, ranking and color')
    p.add_argument('--color-scale', choices=['individual', 'shared'], default='individual')
    p.add_argument('--pathway-axis', choices=['x', 'y'], default='x')
    p.add_argument('--x-axis-length-pt', type=float, default=None,
                   help='Physical x-axis spine length in points; applies when pathways are on x.')
    return p


def load_enrichment(path, cluster):
    enrichment = pd.read_csv(path, low_memory=False)
    required = {'representation','cluster','database','term','overlap_n','p_adj_BH_within_database'}
    if not required <= set(enrichment.columns):
        raise ValueError(f'Missing enrichment columns: {sorted(required-set(enrichment.columns))}')
    available = sorted(enrichment.loc[enrichment.representation == 'DeSCORT', 'cluster'].unique())
    requested = [cluster] if np.isscalar(cluster) else cluster
    missing = [c for c in requested if c not in available]
    if missing:
        raise ValueError(f'Clusters {missing} not found for DeSCORT; available IDs: {available}')
    return enrichment


def select_cluster_enrichment(enrichment: pd.DataFrame, cluster: int, fdr: float, results: Path) -> pd.DataFrame:
    """Export significant DeSCORT terms using database-wide BH correction."""
    selected = enrichment.loc[
        (enrichment["representation"] == "DeSCORT")
        & (enrichment["cluster"] == cluster)
        & (enrichment["p_adj_BH_within_database"] < fdr)
    ].copy()
    selected["overlap_n"] = selected["overlap_n"].astype(int)
    selected["neg_log10_fdr"] = -np.log10(
        np.maximum(selected["p_adj_BH_within_database"].astype(float), 1e-300)
    )
    selected = selected.sort_values(
        ["neg_log10_fdr", "overlap_n", "database", "term"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)
    selected["label"] = selected["database"].astype(str) + "  " + selected["term"].astype(str)
    selected.to_csv(results / f"cluster{cluster}_DeSCORT_enrichment_significant.csv", index=False)
    return selected


def wrap_term_label(term, width=36):
    """Remove annotation IDs and wrap a long pathway name into two lines."""
    name = re.sub(r'\s*\(GO:\d+\)', '', str(term)).replace('_', ' ')
    name = re.sub(r'^(?:GO[ _](?:BP|CC|MF)|CORUM|KEGG|ANNOTATED)\s*[:|—-]?\s+', '', name)
    if len(name) <= width:
        return name
    spaces = [m.start() for m in re.finditer(r'\s+', name)]
    if not spaces:
        middle = len(name)//2
        return name[:middle]+'\n'+name[middle:]
    middle = min(spaces, key=lambda i: abs(i-len(name)/2))
    return name[:middle].rstrip()+'\n'+name[middle:].lstrip()


def prepare_enrichment_plot_data(tested, top_n, p_value_mode='raw', fdr=.05):
    """Apply the requested significance filter and mark the top ranked terms."""
    if top_n < 1:
        raise ValueError('top_n must be positive')
    if 'cluster_size' not in tested or (tested.cluster_size <= 0).any():
        raise ValueError('A positive cluster_size is required to calculate GeneRatio')
    data = tested.copy()
    data['GeneRatio'] = data.overlap_n/data.cluster_size
    data['Count'] = data.overlap_n.astype(int)
    data['p.adjust'] = data.p_adj_BH_within_database.astype(float)
    data['neg_log10_p_adjust'] = -np.log10(np.maximum(data['p.adjust'],1e-300))
    data['neg_log10_p_value'] = -np.log10(np.maximum(data.p_value.astype(float),1e-300))
    if p_value_mode not in ('raw', 'adjusted'):
        raise ValueError('p_value_mode must be raw or adjusted')
    ranking = 'p.adjust' if p_value_mode == 'adjusted' else 'p_value'
    cutoff = fdr if p_value_mode == 'adjusted' else .05
    data = data.sort_values([ranking,'GeneRatio','database','term'],
                            ascending=[True,False,True,True],kind='stable').reset_index(drop=True)
    data['passes_raw_p_005'] = data.p_value < .05
    data['passes_selected_threshold'] = data[ranking] < cutoff
    data['selection_column'] = ranking
    data['selection_cutoff'] = cutoff
    data['plotted'] = data.index.isin(data.index[data.passes_selected_threshold][:top_n])
    data['display_term'] = data.term.map(wrap_term_label)
    return data.loc[data.passes_selected_threshold].copy()


def center_export_title(fig):
    """Center the title over the final tight export, including long term labels."""
    fig.canvas.draw()
    if fig._suptitle is not None:
        bounds = fig.get_tightbbox(fig.canvas.get_renderer())
        fig._suptitle.set_x((bounds.x0 + bounds.width/2) / fig.get_figwidth())
        fig._suptitle.set_ha('center')
        fig.canvas.draw()


def shared_enrichment_color_limits(enrichment, clusters, top_n=10, p_value_mode='raw', fdr=.05):
    """Use one zero-based color range covering the displayed terms in all clusters."""
    column = 'neg_log10_p_adjust' if p_value_mode == 'adjusted' else 'neg_log10_p_value'
    maxima = []
    for cluster in clusters:
        tested = enrichment.loc[
            enrichment.representation.eq('DeSCORT') & enrichment.cluster.eq(cluster)]
        eligible = prepare_enrichment_plot_data(tested, top_n, p_value_mode, fdr)
        values = eligible.loc[eligible.plotted, column].to_numpy(dtype=float)
        if values.size:
            if not np.isfinite(values).all():
                raise ValueError('Enrichment colors must be finite')
            maxima.append(float(values.max()))
    if not maxima:
        return None
    ticks = mpl.ticker.MaxNLocator(nbins=6, integer=True).tick_values(0, max(maxima))
    return 0., float(ticks[-1])


def plot_cluster_enrichment_bubble(selected, cluster, fdr, figures, qa, formats, dpi, top_n=10,
                                   p_value_mode='raw', color_limits=None, pathway_axis='x',
                                   x_axis_length_pt=None):
    """Use the selected P value for filtering, ranking and color; bubble area=Count."""
    qa = qa_directory()
    eligible = prepare_enrichment_plot_data(selected,top_n,p_value_mode,fdr)
    adjusted = p_value_mode == 'adjusted'
    value_label = 'p.adjust' if adjusted else 'raw P'
    cutoff = fdr if adjusted else .05
    figures.mkdir(parents=True, exist_ok=True); qa.mkdir(parents=True, exist_ok=True)
    eligible.to_csv(figures/f'figure_cluster{cluster}_enrichment_bubble_data.csv',index=False)
    selected = eligible.loc[eligible.plotted].copy()
    logging.info('Cluster %s: %d terms pass %s < %g; displaying %d',cluster,len(eligible),value_label,cutoff,len(selected))
    if selected.empty:
        if adjusted:
            with mpl.rc_context({'font.family':'sans-serif', 'font.sans-serif':['Arial','DejaVu Sans'],
                                 'pdf.fonttype':42, 'svg.fonttype':'none'}):
                fig, ax = plt.subplots(figsize=(8.4,4.8), dpi=dpi)
                fig.suptitle(f'Cluster {cluster}', fontsize=14, fontweight='bold', y=.97)
                ax.set_axis_off()
                ax.text(.5,.56,f'Cluster {cluster}: no significant enrichment',
                        transform=ax.transAxes,ha='center',va='center',fontsize=13)
                ax.text(.5,.43,f'No terms with BH-adjusted P < {cutoff:g}',
                        transform=ax.transAxes,ha='center',va='center',fontsize=10)
                center_export_title(fig)
                require_matplotlib_panel_alignment(fig,
                    json_out=str(qa/f'figure_cluster{cluster}_enrichment_bubble.alignment.json'),strict=True)
                export(fig,figures/f'figure_cluster{cluster}_enrichment_bubble',dpi,formats=formats)
        return
    with mpl.rc_context({'font.family':'sans-serif', 'font.sans-serif':['Arial','DejaVu Sans'],
                         'font.size':9, 'pdf.fonttype':42, 'svg.fonttype':'none',
                         'axes.spines.top':False, 'axes.spines.right':False}):
        pathways_x = pathway_axis == 'x'
        width = max(12.,1.25*len(selected)+2)
        if pathways_x and x_axis_length_pt is not None:
            if not np.isfinite(x_axis_length_pt) or x_axis_length_pt <= 0:
                raise ValueError('X-axis length must be finite and positive')
            width = x_axis_length_pt / (72 * (.80 - .09))
        fig, ax = plt.subplots(figsize=(width,8.) if pathways_x
                               else (8.4,max(4.8,.42*len(selected)+1.6)), dpi=dpi)
        # Short plots need extra physical clearance between the x-label and selection note.
        if pathways_x:
            fig.subplots_adjust(left=.09,right=.80,bottom=.44,top=.88)
        else:
            fig.subplots_adjust(left=.47,right=.76,bottom=.20 if len(selected)<5 else .14,top=.88)
        fig.suptitle(f'Cluster {cluster}', fontsize=14, fontweight='bold', y=.97)
        y = np.arange(len(selected)) if pathways_x else np.arange(len(selected))[::-1]
        size_scale = 32.0
        norm = None
        if color_limits is not None:
            low_color, high_color = color_limits
            if not np.isfinite(color_limits).all() or low_color >= high_color:
                raise ValueError('Color limits must be finite and increasing')
            norm = mpl.colors.Normalize(vmin=low_color, vmax=high_color)
        points = ax.scatter(y if pathways_x else selected.GeneRatio,
                            selected.GeneRatio if pathways_x else y, s=size_scale*selected.Count,
                            c=selected['neg_log10_p_adjust' if adjusted else 'neg_log10_p_value'], cmap=mpl.colors.LinearSegmentedColormap.from_list('blue_to_red', ['#2166AC', '#B2182B']),
                            norm=norm, edgecolors='none', linewidths=0, zorder=3)
        if pathways_x:
            labels=[]
            for term in selected.display_term:
                name=' '.join(str(term).split())
                labels.append(wrap_term_label(name,width=0) if len(name.split()) > 2 else name)
            ax.set_xticks(y, labels, rotation=45, ha='right', rotation_mode='anchor')
            for label in ax.get_xticklabels():
                label.set_multialignment('right')
            ax.set(xlabel='Pathway', ylabel='GeneRatio')
        else:
            ax.set_yticks(y, selected.display_term)
            ax.set(xlabel='GeneRatio', ylabel='')
        note = (f'Selection: BH-adjusted P < {cutoff:g}; ranked by BH P (ascending)' if adjusted
                else 'Selection: raw P < 0.05; ranked by P value (ascending)')
        selection_note=fig.text(.50 if pathways_x else .60,.035,note,
                                ha='center', va='center', fontsize=8)
        low, high = selected.GeneRatio.min(), selected.GeneRatio.max()
        pad = max((high-low)*.22,high*.10,.005)
        if pathways_x:
            ax.set_xlim(-.65,len(selected)-.35)
            ax.set_ylim(max(0,low-pad), high+pad)
        else:
            ax.set_xlim(max(0,low-pad), high+pad)
            ax.set_ylim(-.7,len(selected)-.3)
        ax.grid(False);ax.set_axisbelow(True)
        cax = fig.add_axes([.86,.61,.015,.23] if pathways_x else [.82,.59,.025,.25])
        cb=fig.colorbar(points,cax=cax)
        if color_limits is not None:
            cb.set_ticks(mpl.ticker.MaxNLocator(nbins=6, integer=True).tick_values(*color_limits))
        cb.set_label('−log10(BH P)' if adjusted else '−log10(P value)', fontsize=9)
        cb.ax.tick_params(labelsize=8)
        counts = sorted(set(int(v) for v in np.quantile(selected.Count,[0,.5,1])))
        # Give Count its own area. Marker radii are measured in physical points,
        # so large Count bubbles retain their true scale without overlapping.
        radii_pt = np.sqrt(size_scale * np.asarray(counts, dtype=float)) / 2
        legend_height_pt = max(64., float(2*radii_pt.sum() + 9*(len(counts)-1) + 18))
        legend_height = legend_height_pt / (fig.get_figheight()*72)
        count_ax = fig.add_axes([.83,.49-legend_height,.15,legend_height] if pathways_x
                                else [.79, .46-legend_height, .19, legend_height])
        count_ax.set(xlim=(0,1), ylim=(0,1))
        count_ax.set_axis_off()
        count_ax.text(.25,1.03,'Count',ha='center',va='bottom',fontsize=9)
        center_from_top = 8. + radii_pt[0]
        for index, (count, radius) in enumerate(zip(counts, radii_pt)):
            if index:
                center_from_top += radii_pt[index-1] + radius + 9.
            y_position = 1-center_from_top/legend_height_pt
            count_ax.scatter([.25],[y_position],s=size_scale*count,
                             color='#778899',edgecolors='none',linewidths=0)
            count_ax.text(.62,y_position,str(count),ha='left',va='center',fontsize=9)
        stem = figures/f'figure_cluster{cluster}_enrichment_bubble'
        if pathways_x:
            fig.canvas.draw()
            label_bottom=ax.xaxis.label.get_window_extent(fig.canvas.get_renderer()).transformed(
                fig.transFigure.inverted()).y0
            selection_note.set_y(min(.035,label_bottom-12/(72*fig.get_figheight())))
        center_export_title(fig)
        require_matplotlib_panel_alignment(fig,json_out=str(qa/(stem.name+'.alignment.json')),
            overlay_svg=str(qa/(stem.name+'.alignment.svg')),exclude_axes=[cax,count_ax],
            require_panel_labels=False,strict=True)
        export(fig,stem,dpi,formats=formats)

