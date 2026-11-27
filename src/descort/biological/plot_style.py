"""Black axes and lettering without changing biological data colors."""
import matplotlib as mpl
from matplotlib.text import Text


def configure_black_text_axes():
    """Use black axes and lettering before any tutorial figure is drawn."""
    mpl.rcParams.update({
        'text.color': '#000000',
        'axes.edgecolor': '#000000',
        'axes.labelcolor': '#000000',
        'axes.titlecolor': '#000000',
        'xtick.color': '#000000',
        'xtick.labelcolor': '#000000',
        'ytick.color': '#000000',
        'ytick.labelcolor': '#000000',
        'legend.labelcolor': '#000000',
    })


def apply_black_plot_style(fig):
    """Use opaque black axes/text while preserving every data artist and its alpha.

    Apply at export time so seaborn themes and local rc contexts cannot override
    the final appearance. Scatter colors, heatmaps and color scales are retained.
    """
    configure_black_text_axes()
    # Materialize automatic ticks before visiting their artists.
    fig.canvas.draw()
    for ax in fig.axes:
        ax.tick_params(axis='both', which='both', colors='#000000')
        for spine in ax.spines.values():
            spine.set_edgecolor('#000000')
            spine.set_alpha(1)
        for axis in (ax.xaxis, ax.yaxis):
            axis.label.set_color('#000000')
            axis.get_offset_text().set_color('#000000')
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                for line in (tick.tick1line, tick.tick2line):
                    line.set_color('#000000')
                    line.set_markeredgecolor('#000000')
                    line.set_alpha(1)
    for text in fig.findobj(match=Text):
        # Preserve category colors and white counts inside channel bars.
        if text.get_gid() in {'pathway-colored-label', 'cluster-colored-label',
                              'channel-count-label'}:
            continue
        text.set_color('#000000')
        text.set_alpha(1)
        bbox = text.get_bbox_patch()
        if bbox is not None:
            # Cluster labels used white lettering on a dark background.
            face = bbox.get_facecolor()
            if sum(face[:3]) < 1.5 and face[3] > 0:
                bbox.set_facecolor('white')
