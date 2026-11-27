"""Reference-inspired colors and compact area/line comparison panels."""
import matplotlib.pyplot as plt
MINT='#66bea5'
YELLOW='#ffd32d'
RED='#ed1418'
CYAN='#00c7cc'
PALE_BLUE='#d0e3ef'
BLUE='#168ac4'

def error_gap(ax, x, values, reference, color):
    return ax.fill_between(x, values, reference, color=color, alpha=.5,
                           linewidth=0, zorder=1)

def error_line(ax, x, values, color, marker, label, *, reference=False):
    ink = CYAN if reference else color
    line, = ax.plot(x, values, color=ink, linestyle='-.' if reference else '-',
                    marker=marker, markerfacecolor='white' if reference else color,
                    markeredgecolor='#a58b13' if color == YELLOW and not reference else None,
                    markersize=3.2, markeredgewidth=.7, linewidth=1.1, label=label, zorder=4)
    return line

def style(ax):
    ax.set_axisbelow(False)
    ax.grid(True,color='#adadad',lw=.65,alpha=.8)
    for spine in ax.spines.values():
        spine.set_color('#303030');spine.set_linewidth(.9)
    ax.tick_params(direction='in',length=3,width=.7,labelsize=7.5)
    # Baseline references are supplied explicitly by each plot.

def export(fig,out,name):
    fig.savefig(out/(name+'.pdf'))
    fig.savefig(out/(name+'.png'),dpi=300)
    plt.close(fig)
