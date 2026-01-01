"""
Visualization and plotting routines for the population-culture simulation framework.

This module contains plotting code for standard model outputs, threshold
summaries and eta sweeps. It provides high-level plotting functions and the
Plotter class for graph-folder creation, axis scaling, threshold-line
drawing and figure saving.

Most functions in this module are side-effecting: they create graph folders
and write PNG files.
"""

from __future__ import annotations

import os
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import LogFormatter, LogLocator

# Single source of truth for threshold line colors, so a threshold is
# drawn in the same color everywhere it appears -- the vertical lines on
# the N-sweep plots (Plotter.plot's vline/vline2/vline3) and the
# threshold-vs-eta curves (plot_CR_stats_vs_eta).
THRESHOLD_COLORS = {
    "SatT": "red",
    "AT": "green",
    "PFT": "blue",
}
from .analysis_helpers import compute_bootstrap_bands as _compute_bootstrap_bands

# Every graph is drawn at the same size with the same margins and saved
# untrimmed, so all graphs come out at exactly the same pixel size with
# their axes in the same place, and panels line up wherever they are
# combined. Setting the size explicitly also stops it depending on the
# backend's default (6.4 x 4.8 in from a terminal, 6.0 x 4.0 in under an
# IPython inline backend such as Spyder or Jupyter). Graphs carry no
# titles: in the paper the figure captions say what each graph shows.
FIGURE_SIZE = (6.0, 4.0)  # inches
FIGURE_MARGINS = {"left": 0.13, "right": 0.97, "bottom": 0.13, "top": 0.96}
FIGURE_DPI = 300


class _PlainLogFormatter(LogFormatter):
    """Log-axis tick labels as plain numbers (100, 0.004) instead of 1e+02."""

    def _num_to_string(self, x, vmin, vmax):
        return f"{x:g}"


def _new_figure():
    """Create a figure and axes at the standard size and margins."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    fig.subplots_adjust(**FIGURE_MARGINS)
    return fig, ax


def _save_figure(fig, path) -> None:
    """Save a figure untrimmed at the standard resolution, then close it."""
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_time_series(
    pm: dict[str, Any],
    ave_df: pd.DataFrame,
    time,
    simulation_cycles,
    exp_folder_path: str,
    N_string: str,
    in_subfolder: bool,
) -> None:
    """
    Generate standard time-series plots for aggregated simulation outputs.
    
    This function creates a ``Plotter`` for the specified experiment folder and
    produces the standard aggregate simulation graphs over time: cost per
    community, average cost, CR size, average utility, utility per community,
    and population size. The figures are written as PNG files under the graph
    folder managed by ``Plotter``.
    
    Parameters
    ----------
    pm : dict
        Parameter dictionary. Must contain ``model_name``.
    ave_df : pandas.DataFrame
        Aggregated simulation output. Must contain ``cost_per_community``,
        ``cost_average``, ``CR_size``, ``utility_average``,
        ``utility_per_community``, and ``population_size``.
    time : array-like
        Time values used on the x-axis.
    simulation_cycles : int or float
        Upper x-axis limit passed to the individual plots.
    exp_folder_path : str
        Path to the experiment output folder.
    N_string : str
        Optional identifier appended to the model name and used as a
        supplementary graph-folder identifier.
    in_subfolder : bool
        If True, plots are saved under ``graphs/supplementary graphs/<N_string>``.
    
    Returns
    -------
    None
        This function is used for side effects only.
    """
    if len(N_string) > 0:
        model_string = pm["model_name"] + "-" + N_string
    else:
        model_string = pm["model_name"]

    plotter = Plotter(
        exp_folder_path,
        identifier=N_string,
        in_subfolder=in_subfolder,
    )

    plotter.plot(
        time,
        ave_df.cost_per_community,
        "Time",
        "Cost per Community",
        xlim=simulation_cycles,
        ylim=(0, 1),
        model_name=model_string,
        graph_type="cost-per-community",
    )
    plotter.plot(
        time,
        ave_df.cost_average,
        "Time",
        "Average Cost",
        xlim=simulation_cycles,
        ylim=(0, 0.08),
        model_name=model_string,
        graph_type="average-cost",
    )
    plotter.plot(
        time,
        ave_df.CR_size,
        "Time",
        "CR Size",
        xlim=simulation_cycles,
        ylim=(0, 120),
        model_name=model_string,
        graph_type="CR-size",
    )
    plotter.plot(
        time,
        ave_df.utility_average,
        "Time",
        "Average Utility",
        xlim=simulation_cycles,
        ylim=(0, 0.20),
        model_name=model_string,
        graph_type="average-utility",
    )
    plotter.plot(
        time,
        ave_df.utility_per_community,
        "Time",
        "Utility per Community",
        xlim=simulation_cycles,
        ylim=(0, 12.5),
        model_name=model_string,
        graph_type="utility-per-community",
    )
    plotter.plot(
        time,
        ave_df.population_size,
        "Time",
        "Population size",
        xlim=simulation_cycles,
        ylim=(0, 1300),
        model_name=model_string,
        graph_type="final-population",
    )


def get_threshold_kwargs(
    pm: dict[str, Any],
    accum_threshold_empirical,
    sat_threshold_empirical,
    PF_threshold_empirical,
    sat_threshold_ci: dict | None = None,
    accum_threshold_ci: dict | None = None,
    PF_threshold_ci: dict | None = None,
) -> dict[str, float]:
    """
    Return keyword arguments for empirical threshold lines.

    The helper selects which vertical threshold lines should be passed to
    ``Plotter.plot()``. It returns the empirical saturation threshold
    (from ``ah.saturation_threshold_binomial`` -- the population size at
    which pruning becomes systematically binding) as
    ``vline`` (drawn red), the accumulation threshold as ``vline2``
    (drawn green), and the positive-feedback threshold as ``vline3``
    (drawn blue).

    Parameters
    ----------
    pm : dict
        Parameter dictionary. Must contain ``positive_feedback``.
    accum_threshold_empirical : float
        Empirical accumulation threshold.
    sat_threshold_empirical : float
        Empirical saturation threshold (binomial-GLM budget-binding
        detector).
    PF_threshold_empirical : float
        Empirical positive-feedback threshold.
    sat_threshold_ci : dict, optional
        Result of ``ah.bootstrap_saturation_threshold`` (must contain
        ``"ci_lower"``/``"ci_upper"``), used to shade a red confidence
        band around ``vline``. Omitted (no band) if not supplied.
    accum_threshold_ci : dict, optional
        Result of ``ah.bootstrap_accumulation_threshold``, used to shade
        a green confidence band around ``vline2``. Omitted (no band) if
        not supplied.
    PF_threshold_ci : dict, optional
        Result of ``ah.bootstrap_positive_feedback_threshold``, used to
        shade a blue confidence band around ``vline3``. Omitted (no
        band) if not supplied.

    Returns
    -------
    dict
        Keyword arguments suitable for unpacking into ``Plotter.plot()``.
    """
    # Always draw: red = saturation threshold, green = accumulation
    # threshold, blue = positive-feedback threshold.
    return {
        "vline": sat_threshold_empirical,
        "vline2": accum_threshold_empirical,
        "vline3": PF_threshold_empirical,
        "vline_ci": (
            (sat_threshold_ci["ci_lower"], sat_threshold_ci["ci_upper"])
            if sat_threshold_ci is not None else None
        ),
        "vline2_ci": (
            (accum_threshold_ci["ci_lower"], accum_threshold_ci["ci_upper"])
            if accum_threshold_ci is not None else None
        ),
        "vline3_ci": (
            (PF_threshold_ci["ci_lower"], PF_threshold_ci["ci_upper"])
            if PF_threshold_ci is not None else None
        ),
    }


def plot_CR_stats_graphs(
    pm: dict[str, Any],
    df: pd.DataFrame,
    accum_threshold_empirical,
    sat_threshold_empirical,
    PF_threshold_empirical,
    exp_folder_path: str,
    per_rep_data=None,
    n_bootstrap: int = 2000,
    sat_threshold_ci: dict | None = None,
    accum_threshold_ci: dict | None = None,
    PF_threshold_ci: dict | None = None,
) -> None:
    """
    Generate the standard CR-statistics plots as functions of population size.

    This function creates the main summary graphs for a CR-statistics run,
    plotting cost, utility, repertoire size, and final population size against
    initial population size ``N``. All three empirical threshold lines
    (saturation, accumulation, positive-feedback) are drawn on every plot,
    including the final-population plot, which is also where the
    positive-feedback threshold is itself measured from.

    Parameters
    ----------
    pm : dict
        Parameter dictionary. Must contain ``model_name`` and
        ``positive_feedback``.
    df : pandas.DataFrame
        CR-statistics dataframe. Must contain ``N``, ``cost_per_community``,
        ``cost_average``, ``CR_size``, ``utility_average``,
        ``utility_per_community``, and ``population_size``.
    accum_threshold_empirical : float
        Empirical accumulation threshold.
    sat_threshold_empirical : float
        Empirical saturation threshold (from
        ``ah.saturation_threshold_binomial`` -- the population size at
        which pruning becomes systematically binding).
        Drawn as a red vertical line alongside the green accumulation
        threshold line.
    PF_threshold_empirical : float
        Empirical positive-feedback threshold.
    exp_folder_path : str
        Path to the experiment output folder.
    sat_threshold_ci : dict, optional
        Result of ``ah.bootstrap_saturation_threshold``. When supplied,
        a shaded red confidence band is drawn around the saturation
        threshold line. Omitted (no band) if not supplied.
    accum_threshold_ci : dict, optional
        Result of ``ah.bootstrap_accumulation_threshold``. When supplied,
        a shaded green confidence band is drawn around the accumulation
        threshold line. Omitted (no band) if not supplied.
    PF_threshold_ci : dict, optional
        Result of ``ah.bootstrap_positive_feedback_threshold``. When
        supplied, a shaded blue confidence band is drawn around the
        positive-feedback threshold line. Omitted (no band) if not
        supplied.

    Returns
    -------
    None
        This function is used for side effects only.
    """
    N_range = df["N"]
    # With positive feedback the population grows during the run, so the
    # swept value is the initial population size.
    x_label = ("Initial population size" if pm.get("positive_feedback")
               else "Population size")

    plotter = Plotter(exp_folder_path)

    def _ylim(graph_type, default):
        """y-axis limits: `graph_ylim` in the parameters overrides the default."""
        return tuple(pm.get("graph_ylim", {}).get(graph_type, default))
    threshold_kwargs = get_threshold_kwargs(
        pm,
        accum_threshold_empirical,
        sat_threshold_empirical,
        PF_threshold_empirical,
        sat_threshold_ci=sat_threshold_ci,
        accum_threshold_ci=accum_threshold_ci,
        PF_threshold_ci=PF_threshold_ci,
    )

    def _bands(metric):
        """Return bootstrap CI bands for *metric*, or None if unavailable."""
        if per_rep_data is None or metric not in per_rep_data.columns:
            return None
        rng = np.random.default_rng(42)
        # Average cost and utility are pooled over non-empty cycles, so
        # each replicate counts in proportion to its non-empty cycles.
        weight_col = ("n_nonempty"
                      if metric in ("cost_average", "utility_average")
                      and "n_nonempty" in per_rep_data.columns else None)
        return _compute_bootstrap_bands(
            per_rep_data, metric, N_range.to_numpy(),
            N_col="N", n_bootstrap=n_bootstrap, rng=rng, weight_col=weight_col,
        )

    plotter.plot(
        N_range,
        df.cost_per_community,
        x_label,
        "Cost per Community",
        ylim=_ylim("cost-per-community", (0.0, 1)),
        **threshold_kwargs,
        scaling="loglin",
        model_name=pm["model_name"],
        graph_type="cost-per-community",
        ci_bands=_bands("cost_per_community"),
    )
    plotter.plot(
        N_range,
        df.cost_average,
        x_label,
        "Average Cost",
        ylim=_ylim("average-cost", (0, 0.06)),
        **threshold_kwargs,
        scaling="loglin",
        model_name=pm["model_name"],
        graph_type="average-cost",
        ci_bands=_bands("cost_average"),
    )
    plotter.plot(
        N_range,
        df.CR_size,
        x_label,
        "CR Size",
        **threshold_kwargs,
        ylim=_ylim("CR-size", (0, 60)),
        scaling="loglin",
        model_name=pm["model_name"],
        graph_type="CR-size",
        ci_bands=_bands("CR_size"),
    )
    plotter.plot(
        N_range,
        df.utility_average,
        x_label,
        "Average Utility",
        **threshold_kwargs,
        ylim=_ylim("average-utility", (0, 0.20)),
        scaling="loglin",
        model_name=pm["model_name"],
        graph_type="average-utility",
        ci_bands=_bands("utility_average"),
    )
    plotter.plot(
        N_range,
        df.utility_per_community,
        x_label,
        "Utility per Community",
        **threshold_kwargs,
        ylim=_ylim("utility-per-community", (0, 8)),
        scaling="loglin",
        model_name=pm["model_name"],
        graph_type="utility-per-community",
        ci_bands=_bands("utility_per_community"),
    )
    plotter.plot(
        N_range,
        df.population_size,
        "Initial population size",
        "Final Population Size",
        **threshold_kwargs,
        ylim=_ylim("final-population", (0, 1250)),
        scaling="loglin",
        model_name=pm["model_name"],
        graph_type="final-population",
        ci_bands=_bands("population_size"),
    )
    if pm.get("positive_feedback") and "growth" in df.columns:
        # Final / initial population size: 1 where the population does
        # not grow, so growth above the Positive Feedback Threshold is
        # visible at every initial size.
        plotter.plot(
            N_range,
            df.growth,
            x_label,
            "Final / initial population size",
            **threshold_kwargs,
            ylim=_ylim("growth", (0.8, 2)),
            scaling="loglin",
            model_name=pm["model_name"],
            graph_type="growth",
            ci_bands=_bands("growth"),
        )


def plot_CR_stats_vs_eta(pm: dict[str, Any], df: pd.DataFrame) -> None:
    """
    Plot threshold measures and summary CR statistics against eta.
    
    The function plots empirical threshold estimates and selected CR summary
    statistics as functions of the innovation-rate parameter ``eta``. All plots
    use log-log scaling and are written to ``pm["exp_folder_path"]``.
    
    Parameters
    ----------
    pm : dict
        Parameter dictionary. Must contain ``exp_folder_path``, ``model_name``,
        and ``positive_feedback``.
    df : pandas.DataFrame
        Dataframe containing ``eta`` and the columns required by the selected
        plots. The threshold plot draws ``empirical_AT`` and
        ``empirical_SatT`` without positive feedback, and only
        ``empirical_PFT`` with it. If present, the matching
        ``<column>_ci_lower``/``<column>_ci_upper`` columns (as returned
        by ``CR_stats_N_sweep``'s results_dict) are drawn as a shaded
        bootstrap-CI band around each threshold line, same convention as
        the CI shading used elsewhere (``Plotter.plot``'s ``ci_bands``
        and ``vline*_ci``). The same ``<column>_ci_lower``/``_ci_upper``
        convention is used for the six terminal-value plots below
        (``av_cost_at_N_max``, ``CR_size_at_N_max``, ``av_utility_at_N_max``,
        ``utility_per_community_at_N_max``, ``cost_per_community_at_N_max``,
        ``final_population_at_N_max``), so every graph this function
        produces gets a confidence band whenever one is available.

    Returns
    -------
    None
        This function is used for side effects only.

    Notes
    -----
    The function does not pre-check column availability for the required
    columns (``eta`` and the threshold/summary columns) -- missing ones will
    raise ``KeyError`` through pandas. The optional per-threshold CI columns
    are the exception: if either bound column is absent for a given
    threshold, that threshold is simply plotted without a band.
    """
    x = df["eta"]
    xlabel = r"Innovation rate $\eta$"
    scaling = "loglog"
    model_name = pm["model_name"]

    plotter = Plotter(pm["exp_folder_path"])

    # CR_stats_N_sweep computes AT, SatT, and PFT for every eta value.
    # Without feedback there is no Positive Feedback Threshold. With
    # feedback, the run is identical to the Basic Model below the PFT, so
    # all three thresholds are measurements. Same colors as the vertical
    # threshold lines on the N-sweep plots (see THRESHOLD_COLORS).
    if pm["positive_feedback"]:
        threshold_columns = ["empirical_AT", "empirical_SatT", "empirical_PFT"]
        threshold_labels = ["Accumulation Threshold", "Saturation Threshold",
                            "Positive Feedback Threshold"]
        threshold_line_colors = [THRESHOLD_COLORS["AT"], THRESHOLD_COLORS["SatT"],
                                 THRESHOLD_COLORS["PFT"]]
    else:
        threshold_columns = ["empirical_AT", "empirical_SatT"]
        threshold_labels = ["Accumulation Threshold", "Saturation Threshold"]
        threshold_line_colors = [THRESHOLD_COLORS["AT"], THRESHOLD_COLORS["SatT"]]

    # Bootstrap CI bands, same convention as the N-sweep threshold plots
    # (CR_stats_N_sweep / get_threshold_kwargs): each threshold's CI is
    # carried in the results_dict (and hence in df, one row per eta) as
    # "<column>_ci_lower"/"<column>_ci_upper". Missing columns (e.g. an
    # older results_dict without CI keys) degrade gracefully to no band
    # for that series rather than raising, since plot_multiple already
    # skips a None entry.
    threshold_ci_bands = []
    for col in threshold_columns:
        lower_col, upper_col = f"{col}_ci_lower", f"{col}_ci_upper"
        if lower_col in df.columns and upper_col in df.columns:
            threshold_ci_bands.append({"ci_lower": df[lower_col], "ci_upper": df[upper_col]})
        else:
            threshold_ci_bands.append(None)

    plotter.plot_multiple(
        x=x,
        y_list=[df[col] for col in threshold_columns],
        labels=threshold_labels,
        xlabel=xlabel,
        ylabel="Threshold value",
        scaling=scaling,
        model_name=model_name,
        graph_type="thresholds-vs-eta",
        ci_bands_list=threshold_ci_bands,
        colors=threshold_line_colors,
    )

    plot_specs = [
        {
            "column": "av_cost_at_N_max",
            "ylabel": "Average Cost",
            "graph_type": "average-cost-vs-eta",
        },
        {
            "column": "CR_size_at_N_max",
            "ylabel": "CR Size",
            "graph_type": "CR-size-vs-eta",
        },
        {
            "column": "av_utility_at_N_max",
            "ylabel": "Average Utility",
            "graph_type": "average-utility-vs-eta",
        },
        {
            "column": "utility_per_community_at_N_max",
            "ylabel": "Utility per Community",
            "graph_type": "utility-per-community-vs-eta",
        },
        {
            "column": "cost_per_community_at_N_max",
            "ylabel": "Cost per Community",
            "graph_type": "cost-per-community-vs-eta",
        },
        {
            "column": "final_population_at_N_max",
            "ylabel": "Final Population Size",
            "graph_type": "final-population-vs-eta",
        },
    ]

    for spec in plot_specs:
        # Same graceful-degrade convention as threshold_ci_bands above:
        # a missing bound column (e.g. an older results_dict) just means
        # no band for that plot, not an error.
        lower_col = f"{spec['column']}_ci_lower"
        upper_col = f"{spec['column']}_ci_upper"
        if lower_col in df.columns and upper_col in df.columns:
            ci_bands = {"ci_lower": df[lower_col], "ci_upper": df[upper_col]}
        else:
            ci_bands = None

        plotter.plot(
            x,
            df[spec["column"]],
            xlabel,
            spec["ylabel"],
            scaling=scaling,
            model_name=model_name,
            graph_type=spec["graph_type"],
            ci_bands=ci_bands,
        )


class Plotter:
    """
    Utility class for generating and saving plots for simulation outputs.
    
    This class centralizes graph production for the model. It creates graph
    folders, saves figures, handles linear and logarithmic axis scaling, draws
    optional threshold markers, fits simple curves when requested, and logs
    fitted equations to the experiment log.
    
    Notes
    -----
    The ``show_fig`` and ``datetime_id`` constructor arguments are stored on the
    instance. In the current implementation, plotting methods save and close
    figures rather than displaying them interactively.
    """

    def __init__(
        self,
        exp_path: str,
        identifier: str = "",
        datetime_id: str = "",
        show_fig: bool = False,
        in_subfolder: bool = False,
    ):
        """
        Initialize a Plotter instance and create the output folder structure.
        
        Parameters
        ----------
        exp_path : str
            Path to the experiment output folder.
        identifier : str, default=""
            Optional identifier used as the final folder name when
            ``in_subfolder`` is True.
        datetime_id : str, default=""
            Stored on the instance but not otherwise used by the current plotting
            methods.
        show_fig : bool, default=False
            Stored on the instance as ``show_figure``. The current plotting methods
            save and close figures and do not use this flag to display them.
        in_subfolder : bool, default=False
            If True, figures are written under
            ``<exp_path>/graphs/supplementary graphs/<identifier>``. Otherwise they
            are written under ``<exp_path>/graphs``.
        
        Attributes
        ----------
        exp_path : str
            Experiment output folder.
        folder_path : str
            Folder where figures will be saved.
        log_path : str
            Path to ``experiment_log.log`` under ``exp_path``.
        """
        self.exp_path = exp_path
        self.folder_name = "graphs"
        self.folder_path = os.path.join(exp_path, self.folder_name)

        if in_subfolder:
            self.subfolder_name = "supplementary graphs"
            self.folder_path = os.path.join(self.folder_path, self.subfolder_name)
            os.makedirs(self.folder_path, exist_ok=True)
            self.folder_path = os.path.join(self.folder_path, identifier)

        os.makedirs(self.folder_path, exist_ok=True)
        self.show_figure = show_fig
        self.datetime_id = datetime_id
        self.log_path = os.path.join(exp_path, "experiment_log.log")

    def plot_multiple(
        self,
        x,
        y_list,
        labels,
        xlabel: str,
        ylabel: str,
        ylim=None,
        scaling: str = "linlin",
        model_name: str = "model",
        graph_type: str = "graph",
        ci_bands_list=None,
        colors=None,
    ) -> None:
        """
        Plot multiple y-series against a common x-series and save the figure.

        Each series is filtered for finite values, and logarithmic scaling
        additionally filters non-positive values on the relevant axis. Series with
        no valid points are skipped; if no series can be plotted, no file is saved.

        Parameters
        ----------
        x : array-like
            Common x-axis values.
        y_list : iterable of array-like
            Collection of y-series to plot.
        labels : iterable of str
            Labels used in the legend. The method iterates with ``zip(y_list,
            labels)``, so extra series or labels are ignored.
        xlabel : str
            X-axis label.
        ylabel : str
            Y-axis label.
        ylim : tuple, float, or None, default=None
            Optional y-axis limit. A tuple is interpreted as ``(lower, upper)``.
            A scalar sets the upper limit, with the lower limit chosen from the
            scaling mode.
        scaling : {"linlin", "loglog", "loglin", "linlog"}, default="linlin"
            Axis scaling mode. Invalid values are treated as ``"linlin"``.
        model_name : str, default="model"
            Prefix used in the saved filename and plot title.
        graph_type : str, default="graph"
            Suffix used in the saved filename and plot title.
        ci_bands_list : iterable of (dict or None), optional
            One entry per series (same order as ``y_list``/``labels``,
            zipped together so extra entries are ignored). Each entry is
            either ``None`` (no band for that series) or a dict with the
            same keys ``Plotter.plot``'s ``ci_bands`` accepts --
            ``"ci_lower"``/``"ci_upper"`` (shaded via
            ``ax.fill_between`` at ``alpha=0.15``) and/or
            ``"q25"``/``"q75"`` (at ``alpha=0.35``) -- each an
            array-like aligned with ``x`` (before masking). The band is
            drawn in that series' own line color, same convention as
            the single-series bootstrap CI shading in ``Plotter.plot``.
            Defaults to no bands for any series.
        colors : iterable of (str or None), optional
            One entry per series (same order as ``y_list``/``labels``).
            A string fixes that series' line (and CI band) color; ``None``
            leaves it to matplotlib's default cycle. Used to keep the
            threshold curves in ``THRESHOLD_COLORS``, matching the
            vertical threshold lines drawn by ``Plotter.plot``. Defaults
            to the default cycle for every series.

        Returns
        -------
        None
            This method is used for side effects only.
        """
        x = np.asarray(x, dtype=float)

        ok_values = ["linlin", "loglog", "loglin", "linlog"]
        if scaling not in ok_values:
            scaling = "linlin"

        if ci_bands_list is None:
            ci_bands_list = [None] * len(labels)

        if colors is None:
            colors = [None] * len(labels)

        fig, ax = _new_figure()

        plotted_any = False

        for y, label, ci_bands, color in zip(y_list, labels, ci_bands_list, colors):
            y = np.asarray(y, dtype=float)

            mask = np.isfinite(x) & np.isfinite(y)

            if scaling == "loglog":
                mask = mask & (x > 0) & (y > 0)
            elif scaling == "loglin":
                mask = mask & (x > 0)
            elif scaling == "linlog":
                mask = mask & (y > 0)

            if not np.any(mask):
                print(f"Warning: No valid data points for series '{label}'.")
                continue

            plot_kwargs = {} if color is None else {"color": color}
            line, = ax.plot(
                x[mask],
                y[mask],
                marker="o",
                linewidth=1.8,
                markersize=4,
                label=label,
                **plot_kwargs,
            )
            plotted_any = True

            # --- Bootstrap CI shading, same convention as Plotter.plot()'s
            # single-series ci_bands: fill_between in the line's own
            # color, drawn after the line so the translucent band sits
            # over it without hiding it.
            if ci_bands is not None:
                line_color = line.get_color()
                bands_plot = {
                    k: np.asarray(v, dtype=float)[mask] for k, v in ci_bands.items()
                }
                if "ci_lower" in bands_plot and "ci_upper" in bands_plot:
                    ax.fill_between(
                        x[mask], bands_plot["ci_lower"], bands_plot["ci_upper"],
                        alpha=0.15, color=line_color, linewidth=0,
                    )
                if "q25" in bands_plot and "q75" in bands_plot:
                    ax.fill_between(
                        x[mask], bands_plot["q25"], bands_plot["q75"],
                        alpha=0.35, color=line_color, linewidth=0,
                    )

        if not plotted_any:
            print("Warning: No valid data points available for plotting.")
            plt.close(fig)
            return

        self._apply_axis_scaling_and_format(ax, scaling)

        if ylim is not None:
            if isinstance(ylim, tuple):
                ax.set_ylim(ylim[0], ylim[1])
            else:
                if scaling in ["loglog", "linlog"]:
                    ax.set_ylim(1e-6, ylim)
                else:
                    ax.set_ylim(0, ylim)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, which="major", linestyle="--", linewidth=0.5)
        ax.legend()

        filename = os.path.join(self.folder_path, f"{model_name}_{graph_type}.png")
        _save_figure(fig, filename)

    def plot(
        self,
        x,
        y,
        xlabel: str,
        ylabel: str,
        xlim=None,
        ylim=None,
        marker: str = "",
        color: str = "",
        linewidth="",
        x2=None,
        y2=None,
        color2=None,
        title: str = "",
        scaling: str = "linlin",
        linestyle: str = "-",
        vline=None,
        vline2=None,
        vline3=None,
        vline_ci=None,
        vline2_ci=None,
        vline3_ci=None,
        hline=None,
        hline2=None,
        model_name: str = "unspecified",
        graph_type: str = "unspecified",
        ci_bands=None,
    ) -> None:
        """
        Plot one primary series, optionally add a second series, and save the
        figure.
        
        The method filters invalid values, applies linear or logarithmic scaling,
        draws optional threshold lines and saves the resulting plot.
        
        Parameters
        ----------
        x, y : array-like
            Primary data series.
        xlabel, ylabel : str
            Axis labels.
        xlim, ylim : tuple, float, or None, optional
            Optional axis limits. A tuple is interpreted as explicit lower and upper
            limits. A scalar sets the upper limit, with the lower limit chosen from
            the scaling mode.
        marker, color, linewidth : str, optional
            Optional styling applied to the primary line when non-empty.
        x2, y2 : array-like, optional
            Optional secondary data series.
        color2 : str, optional
            Optional color for the secondary line.
        title : str, default=""
            Plot title. If omitted, the title is generated from ``ylabel`` and
            ``xlabel``.
        scaling : {"linlin", "loglog", "loglin", "linlog"}, default="linlin"
            Axis scaling mode. Invalid values are treated as ``"linlin"``.
        linestyle : str, default="-"
            Optional line style for the primary line.
        vline, vline2, vline3 : float, optional
            Optional vertical threshold markers. By convention (see
            ``get_threshold_kwargs``): vline=red=empirical saturation
            threshold (binomial-GLM budget-binding detector),
            vline2=green=accumulation threshold, vline3=blue=positive-
            feedback threshold.
        vline_ci, vline2_ci, vline3_ci : tuple of (float, float), optional
            Optional ``(ci_lower, ci_upper)`` bounds shaded as a
            translucent vertical band around ``vline``/``vline2``/
            ``vline3`` respectively (same color, lower alpha). Skipped
            if either bound is not finite (e.g. the bootstrap found no
            valid resamples) or if the corresponding vline is not drawn.
        hline, hline2 : float, optional
            Optional horizontal threshold markers.
        model_name : str, default="unspecified"
            Prefix used in the saved filename.
        graph_type : str, default="unspecified"
            Suffix used in the saved filename.
        
        Returns
        -------
        None
            The figure is saved as ``<model_name>-<graph_type>.png``; nothing is
            saved if no valid data points are available.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        ok_values = ["linlin", "loglog", "loglin", "linlog"]
        if scaling not in ok_values:
            scaling = "linlin"

        mask = np.isfinite(x) & np.isfinite(y)

        if scaling == "loglog":
            mask = mask & (x > 0) & (y > 0)
        elif scaling == "loglin":
            mask = mask & (x > 0)
        elif scaling == "linlog":
            mask = mask & (y > 0)

        if not np.any(mask):
            print("Warning: No valid data points available for plotting.")
            return

        x_plot = x[mask]
        y_plot = y[mask]

        fig, ax = _new_figure()
        line1, = ax.plot(x_plot, y_plot)

        if color != "":
            line1.set_color(color)

        if marker != "":
            line1.set_marker(marker)

        if linewidth != "":
            line1.set_linewidth(linewidth)

        if linestyle != "-":
            line1.set_linestyle(linestyle)

        # --- Bootstrap CI shading ---
        if ci_bands is not None:
            line_color = line1.get_color()
            bands_plot = {k: np.asarray(v, dtype=float)[mask] for k, v in ci_bands.items()}
            if "ci_lower" in bands_plot and "ci_upper" in bands_plot:
                ax.fill_between(
                    x_plot, bands_plot["ci_lower"], bands_plot["ci_upper"],
                    alpha=0.15, color=line_color, linewidth=0
                )
            if "q25" in bands_plot and "q75" in bands_plot:
                ax.fill_between(
                    x_plot, bands_plot["q25"], bands_plot["q75"],
                    alpha=0.35, color=line_color, linewidth=0
                )

        if x2 is not None and y2 is not None:
            x2 = np.asarray(x2, dtype=float)
            y2 = np.asarray(y2, dtype=float)

            mask2 = np.isfinite(x2) & np.isfinite(y2)

            if scaling == "loglog":
                mask2 = mask2 & (x2 > 0) & (y2 > 0)
            elif scaling == "loglin":
                mask2 = mask2 & (x2 > 0)
            elif scaling == "linlog":
                mask2 = mask2 & (y2 > 0)

            if np.any(mask2):
                if color2 is not None:
                    ax.plot(x2[mask2], y2[mask2], color=color2)
                else:
                    ax.plot(x2[mask2], y2[mask2])

        self._apply_axis_scaling_and_format(ax, scaling)

        if xlim is not None:
            if isinstance(xlim, tuple):
                ax.set_xlim(xlim[0], xlim[1])
            else:
                ax.set_xlim(0, xlim)
        elif np.any(np.isfinite(x) & ~np.isfinite(y)):
            # Some sweep points are undefined (NaN), e.g. averages over an
            # empty CR. Keep the x-axis spanning the whole sweep, with
            # matplotlib's default 5% margins, so it matches the other
            # figures instead of shrinking to the defined points.
            x_all = x[np.isfinite(x)]
            if scaling in ["loglog", "loglin"]:
                x_all = x_all[x_all > 0]
                lo, hi = x_all.min(), x_all.max()
                pad = (hi / lo) ** 0.05
                ax.set_xlim(lo / pad, hi * pad)
            else:
                lo, hi = x_all.min(), x_all.max()
                pad = 0.05 * (hi - lo)
                ax.set_xlim(lo - pad, hi + pad)

        if ylim is not None:
            if isinstance(ylim, tuple):
                ax.set_ylim(ylim[0], ylim[1])
            else:
                if scaling in ["loglog", "linlog"]:
                    ax.set_ylim(1e-6, ylim)
                else:
                    ax.set_ylim(0, ylim)

        # np.isfinite guards against nan (the detector's "no threshold
        # found" result -- shouldn't be drawn) and +/-inf. It's also a
        # backstop against a threshold value that lies outside the
        # plotted data: axvline still extends the x-axis to reach a
        # far-off but finite point, silently distorting the graph
        # (compressing the real data into a fraction of the plot) --
        # the detectors themselves are expected to return nan in that
        # case (see saturation_threshold_binomial), not a finite
        # out-of-range value, but this keeps a bug there from also
        # corrupting every plot downstream.
        # Band drawn before the line, so the dashed line sits visually
        # on top of its own (semi-transparent) confidence shading.
        if (
            vline_ci is not None
            and np.isfinite(vline_ci[0])
            and np.isfinite(vline_ci[1])
        ):
            ax.axvspan(vline_ci[0], vline_ci[1], color=THRESHOLD_COLORS["SatT"], alpha=0.12, linewidth=0)

        if vline is not None and np.isfinite(vline):
            ax.axvline(x=vline, color=THRESHOLD_COLORS["SatT"], linestyle="--")

        if (
            vline2_ci is not None
            and np.isfinite(vline2_ci[0])
            and np.isfinite(vline2_ci[1])
        ):
            ax.axvspan(vline2_ci[0], vline2_ci[1], color=THRESHOLD_COLORS["AT"], alpha=0.12, linewidth=0)

        if vline2 is not None and np.isfinite(vline2):
            ax.axvline(x=vline2, color=THRESHOLD_COLORS["AT"], linestyle="--")

        if (
            vline3_ci is not None
            and np.isfinite(vline3_ci[0])
            and np.isfinite(vline3_ci[1])
        ):
            ax.axvspan(vline3_ci[0], vline3_ci[1], color=THRESHOLD_COLORS["PFT"], alpha=0.12, linewidth=0)

        if vline3 is not None and np.isfinite(vline3):
            ax.axvline(x=vline3, color=THRESHOLD_COLORS["PFT"], linestyle="--")

        if hline is not None:
            ax.axhline(y=hline, color="red", linestyle="--")

        if hline2 is not None:
            ax.axhline(y=hline2, color="green", linestyle="--")

        if xlabel != "" and ylabel != "":
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)

        ax.grid(True, which="major", linestyle="--", linewidth=0.5)

        file_path = os.path.join(
            self.folder_path,
            "{}.png".format(model_name + "-" + graph_type),
        )
        _save_figure(fig, file_path)

    

    def _apply_axis_scaling_and_format(self, ax, scaling: str) -> None:
        """
        Apply axis scaling and logarithmic tick formatting to a matplotlib axis.
        
        The helper applies log scaling to the requested axes and uses
        plain-number tick labels (100, 0.004) rather than scientific
        notation. Invalid scaling values are treated as
        ``"linlin"``.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axis object to modify.
        scaling : {"linlin", "loglog", "loglin", "linlog"}
            Requested axis scaling mode.
        
        Returns
        -------
        None
            The axis is modified in place.
        """
        if scaling not in ["linlin", "loglog", "loglin", "linlog"]:
            scaling = "linlin"

        if scaling in ["loglog", "loglin"]:
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10))
            # Plain numbers (100, 0.01, 40, 0.004) on both major and minor
            # ticks. Minor ticks are labelled only when the axis spans less
            # than a decade, as matplotlib does by default.
            ax.xaxis.set_major_formatter(_PlainLogFormatter())
            ax.xaxis.set_minor_formatter(_PlainLogFormatter(labelOnlyBase=False))

        if scaling in ["loglog", "linlog"]:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10))
            ax.yaxis.set_major_formatter(_PlainLogFormatter())
            ax.yaxis.set_minor_formatter(_PlainLogFormatter(labelOnlyBase=False))

