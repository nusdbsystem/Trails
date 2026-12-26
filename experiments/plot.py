"""What the figures share: the settings of matplotlib, the markers and line styles, and the legend as a file."""
import warnings

import matplotlib
matplotlib.use("Agg")  # figures go to files
from matplotlib import pyplot as plt

TICK_SIZE = 20
matplotlib.rc('xtick', labelsize=TICK_SIZE)
matplotlib.rc('ytick', labelsize=TICK_SIZE)
plt.rcParams['axes.labelsize'] = TICK_SIZE
plt.rcParams['pdf.fonttype'] = 42  # fonts are embedded as TrueType
plt.rcParams['ps.fonttype'] = 42

MARKERS = ["o", "*", "<", "^", "s", "d", "D", ">", "h"]
LINE_STYLES = ['-.', '--', '-', ':']
BAR_COLORS = ['#729ECE', '#FFB579', '#98DF8A']
BAR_HATCHES = ['/', '\\', 'x']
SHADE = 0.2  # of the band between the 25% and the 75% quantile


def save(fig, path: str) -> str:
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    return path


def save_legend(fig, path: str, labels: list = None, columns: int = 9) -> str:
    """The legend of `fig` as a figure of its own: the entries `labels`, in this order (default: all of them)."""
    drawn = {}
    for ax in fig.axes:
        handles, names = ax.get_legend_handles_labels()
        drawn.update(zip(names, handles))
    labels = labels or list(drawn)
    legend = plt.figure(figsize=(5, 0.3))
    legend.legend([drawn[label] for label in labels], labels, loc='center', ncol=columns, fancybox=True,
                  shadow=True, scatterpoints=1, fontsize=15)
    return save(legend, path)


def draw(fn, *args, **kwargs):
    """Calls a drawing function with warnings ignored: the engine turns every warning into an error
    (src/utils/train_utils.py), and with some versions of matplotlib a note on the figure layout would stop the run."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)
