"""Plot the linear slip-weakening friction law mu(slip) used by the SLIP_DEPENDENT contact model.

The law (as implemented in engines/src/mech/contact.cpp, FrictionModel::SLIP_DEPENDENT):

    mu(d) = mu_s + (mu_d - mu_s) * d / Dc,   0 < d <= Dc
    mu(d) = mu_d,                            d  > Dc
    mu(0) = mu_s

i.e. friction drops linearly from the static value mu_s at zero slip to the dynamic value mu_d
once the slip reaches the critical slip distance Dc, and stays at mu_d afterwards.

NB: a commonly circulated slide writes this as mu = mu_s + (d - Dc)/Dc * (mu_d - mu_s), which is a
typo -- that expression gives 2*mu_s - mu_d at d = 0 and mu_s at d = Dc, i.e. the reverse of the
curve it is drawn next to. The form used here matches both the drawn curve and the C++ code.

Model parameter names: mu_s is contact.mu0, mu_d is sd_props.mu_dyn, Dc is sd_props.crit_distance
(named Dc on the C++ side). The values currently active in model.py are mu_s=0.52, mu_d=0.2, Dc=0.02.
"""
import os
import numpy as np
from matplotlib import pyplot as plt

output_directory = 'friction_law_plots'
os.makedirs(output_directory, exist_ok=True)

# Font/line sizes tuned for slides: readable when the figure is scaled down into a presentation.
FS_TITLE = 24
FS_LABEL = 22
FS_TICK = 20
FS_LEGEND = 20
FS_GUIDE = 24   # the mu_s / mu_d / D_c guide-line tick labels
FS_FORMULA = 32  # the mu(slip) expression on the schematic
LINEWIDTH = 3.5


def slip_weakening_mu(slip, mu_s, mu_d, Dc):
    """Linear slip-weakening friction coefficient at the given slip value(s).

    slip may be a scalar or an array; Dc is the critical slip distance (m).
    """
    slip = np.asarray(slip, dtype=float)
    # np.clip caps the linear ramp at Dc, which reproduces the constant mu_d branch for slip > Dc
    return mu_s + (mu_d - mu_s) * np.clip(slip / Dc, 0.0, 1.0)


def plot_friction_law(param_sets, fname, title=None, slip_max_factor=2.0, annotate=None,
                      legend_title=None):
    """Plot mu(slip) for one or more (mu_s, mu_d, Dc) parameter sets.

    param_sets: list of dicts with keys 'mu_s', 'mu_d', 'Dc' and optionally 'label'.
    legend_title: header line for the legend -- use it for parameters held fixed across the curves,
                  so they need not be repeated in every entry (nor put in the plot title).
    slip_max_factor: x-axis extends to slip_max_factor * max(Dc), so the mu_d plateau is visible.
    annotate: 'single'    -- guide lines at mu_s / mu_d / Dc, tick labels carrying both the symbol
                             and its numeric value;
              'schematic' -- guide lines with symbols only: no numbers, no tick values anywhere
                             (a generic sketch of the law, like the textbook figure);
              None        -- plain numeric axes, no guide lines (clearer with several curves).
    A legend is drawn only when more than one curve shares the plot.
    """
    slip_max = slip_max_factor * max(p['Dc'] for p in param_sets)
    slip = np.linspace(0.0, slip_max, 1000)

    fig, ax = plt.subplots(figsize=(9, 6.5))
    for p in param_sets:
        label = p.get('label', r'$\mu_s$=%g, $\mu_d$=%g, $D_c$=%g' % (p['mu_s'], p['mu_d'], p['Dc']))
        ax.plot(slip, slip_weakening_mu(slip, p['mu_s'], p['mu_d'], p['Dc']), lw=LINEWIDTH, label=label)

    ax.tick_params(axis='both', labelsize=FS_TICK)
    if annotate in ('single', 'schematic') and len(param_sets) == 1:
        p = param_sets[0]
        ax.axhline(p['mu_s'], color='k', ls=':', lw=1.2)
        ax.axhline(p['mu_d'], color='k', ls=':', lw=1.2)
        # the Dc guide stops where it meets the curve (at mu_d) instead of spanning the full height,
        # as in the reference figure -- above that it would only cut through the formula text.
        # Lock the y-limits afterwards so this segment does not disturb the autoscaled range.
        ylim = ax.get_ylim()
        ax.plot([p['Dc'], p['Dc']], [ylim[0], p['mu_d']], color='k', ls=':', lw=1.2)
        ax.set_ylim(ylim)
        ax.set_yticks([p['mu_d'], p['mu_s']])
        ax.set_xticks([0.0, p['Dc']])
        if annotate == 'single':  # symbol + numeric value on each key tick
            ax.set_yticklabels([r'$\mu_d$=%g' % p['mu_d'], r'$\mu_s$=%g' % p['mu_s']], fontsize=FS_GUIDE)
            ax.set_xticklabels(['0', r'$D_c$=%g' % p['Dc']], fontsize=FS_GUIDE)
        else:                     # schematic: symbols only, no values
            ax.set_yticklabels([r'$\mu_d$', r'$\mu_s$'], fontsize=FS_GUIDE)
            ax.set_xticklabels(['', r'$D_c$'], fontsize=FS_GUIDE)

    if annotate == 'schematic':
        # mu(slip) in the form conventionally used for the linear slip-weakening law (Ida 1972,
        # Palmer & Rice 1973, Andrews 1976): start from mu_s and subtract the weakening. Laid out
        # like the reference figure -- expression on the left of each row, branch condition on the
        # right. Algebraically identical to the mu_s + (delta/Dc)*(mu_d - mu_s) of contact.cpp, and
        # NOT the (delta - Dc)/Dc some slides carry (that gives 2*mu_s - mu_d at delta = 0 and mu_s
        # at delta = Dc, i.e. the reverse of the curve drawn beside it).
        # Expressions left-anchored, conditions right-anchored to the axes edge: at this font size a
        # fixed x for the conditions either collides with the formula or overflows the frame.
        # x=0.24 keeps the lower row clear of the curve, which passes below it there.
        ax.text(0.24, 0.86, r'$\mu = \mu_s - (\mu_s - \mu_d)\,\frac{\delta}{D_c}$',
                transform=ax.transAxes, fontsize=FS_FORMULA, va='center')
        ax.text(0.99, 0.86, r'$\delta < D_c$',
                transform=ax.transAxes, fontsize=FS_FORMULA, va='center', ha='right')
        ax.text(0.24, 0.66, r'$\mu = \mu_d$',
                transform=ax.transAxes, fontsize=FS_FORMULA, va='center')
        ax.text(0.99, 0.66, r'$\delta \geq D_c$',
                transform=ax.transAxes, fontsize=FS_FORMULA, va='center', ha='right')

    ax.set_xlabel('slip' if annotate == 'schematic' else 'slip, m', fontsize=FS_LABEL)
    ax.set_ylabel('friction coefficient', fontsize=FS_LABEL)
    ax.set_xlim(0.0, slip_max)
    # the schematic carries no title (the axes and the formula say it all), like the reference figure
    if annotate != 'schematic':
        ax.set_title(title if title else 'Linear slip-weakening friction law', fontsize=FS_TITLE)
    elif title:
        ax.set_title(title, fontsize=FS_TITLE)
    # Parameter values live in the legend, not in the title -- so every plot with a curve to name
    # gets one. The schematic is the exception: it shows no values at all.
    if annotate != 'schematic':
        leg = ax.legend(fontsize=FS_LEGEND, title=legend_title)
        if legend_title:
            leg.get_title().set_fontsize(FS_LEGEND)
    if annotate != 'schematic':  # a schematic has no numeric axes, so a grid would be meaningless
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(output_directory, fname)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print('wrote', out)


if __name__ == '__main__':
    set1 = {'mu_s': 0.6, 'mu_d': 0.4, 'Dc': 0.005}
    set2 = {'mu_s': 0.52, 'mu_d': 0.2, 'Dc': 0.02}  # the set currently used in model.py

    # Titles stay generic ('Linear slip-weakening friction law'); the parameter values are carried
    # by the legend of each plot instead.

    # 1. mu_s = 0.6, mu_d = 0.4, Dc = 0.005
    plot_friction_law([set1], 'friction_set1.png', annotate='single')

    # 2. mu_s = 0.52, mu_d = 0.2, Dc = 0.02
    plot_friction_law([set2], 'friction_set2.png', annotate='single')

    # 3. sets (1) and (2) together
    plot_friction_law([set1, set2], 'friction_set1_and_set2.png')

    # 4. mu_s = 0.6, Dc = 0.005, sweep over mu_d -- the two fixed parameters head the legend so they
    # are stated once instead of being repeated in all six entries.
    mu_d_sweep = [0.28, 0.3, 0.35, 0.4, 0.45, 0.5]
    plot_friction_law([{'mu_s': 0.6, 'mu_d': mu_d, 'Dc': 0.005,
                        'label': r'$\mu_d$=%g' % mu_d} for mu_d in mu_d_sweep],
                      'friction_mu_d_sweep.png',
                      legend_title=r'$\mu_s$=0.6, $D_c$=0.005')

    # 5. schematic: shape of the law only -- symbolic mu_s / mu_d / Dc, no values, no tick numbers,
    # no title, with the mu(slip) formula written on the plot (as in the reference figure).
    # The underlying numbers only set the aspect of the sketch, they are never shown.
    plot_friction_law([{'mu_s': 0.6, 'mu_d': 0.4, 'Dc': 0.005}], 'friction_schematic.png',
                      annotate='schematic')
