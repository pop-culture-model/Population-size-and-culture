"""
Experiment folders, parameter records and logs for the population and culture model.

This module contains helper functions and a small logging class used to
manage parameter files, simulation folders, experiment folders, parameter
snapshots, log output, and runtime reporting.

Most functions in this module are deliberately side-effecting. They create
folders, copy source files, write JSON files, append to logs and print
diagnostic messages.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
from collections import OrderedDict
from datetime import datetime
from typing import Any

import pandas as pd
from pathlib import Path





class Printer:
    """
    Simple helper class for writing messages and dataframes to an experiment log, with optional console output.

    This class centralizes routine printing and logging operations used during
    simulations and analyses. It supports writing ordinary text, pandas dataframes,
    and pandas series to a log file, and can also print messages to the console
    unless suppressed.

    Parameters
    ----------
    log : str
        Path to the log file to which output will be appended.

    Attributes
    ----------
    log_path : str
        Path to the log file.

    Notes
    -----
    - If `msg` is a pandas DataFrame or Series, `print()` writes its string
      representation rather than CSV output.
    - The `write_df_to_log()` method writes dataframe content as CSV.
    - All output is appended to the existing log file rather than overwriting it.
    """

    def __init__(self, log: str):
        self.log_path = log

    def print(self, msg: Any, log_only: bool = False) -> None:
        """
        Write a message to the log file and optionally print it to the console.

        Parameters
        ----------
        msg : object
            Message or object to log. DataFrames and Series are written with
            `to_string()`; other objects are converted with `str()`.
        log_only : bool, default=False
            If True, suppress console output and write only to the log file.

        Returns
        -------
        None
            This method is used for side effects only.
        """
        if isinstance(msg, (pd.DataFrame, pd.Series)):
            msg_str = msg.to_string()
        else:
            msg_str = str(msg)

        if not log_only:
            print(msg_str)

        with open(self.log_path, "a", encoding="utf-8") as file:
            file.write(msg_str + "\n")

    def write_df_to_log(self, df: pd.DataFrame, message: str) -> str:
        """
        Append a message and dataframe to this printer's log file.

        This method writes `message` directly to `self.log_path`, appends the dataframe
        to the same file in CSV format, and returns the CSV representation of the
        dataframe as a string.

        Parameters
        ----------
        df : pandas.DataFrame
            Dataframe to append to the log.
        message : str
            Header message written immediately before the dataframe.

        Returns
        -------
        str
            CSV-formatted string representation of `df`, without the index.

        Notes
        -----
        - This method does not add a blank line before `message`.
        - The dataframe is appended in CSV format with `index=False`.
        """
        with open(self.log_path, "a", encoding="utf-8") as file:
            file.write(message)
        df.to_csv(self.log_path, index=False, mode="a")
        return df.to_csv(index=False)


def prepare_simulation(
    data: dict[str, Any],
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """
    Prepare simulation-level metadata and create the main output folder.

    This function creates the top-level simulation output directory, generates a
    simulation timestamp, and stores the resulting metadata back into the parameter
    dictionary.

    Parameters
    ----------
    data : dict
        Simulation parameter dictionary.
    project_root : str or pathlib.Path, optional
        Root directory of the project. If omitted, the current working directory
        is used.

    Returns
    -------
    dict
        The input dictionary, updated with `project_root`, `folder_path`, and
        `sim_datetime`.

    Notes
    -----
    - The simulation results folder is created in the project root.
    - The folder name is currently fixed as `"Simulation results"`.
    - The function mutates `data` in place and also returns it.
    """
    if project_root is None:
        project_root = Path.cwd()
    else:
        project_root = Path(project_root).resolve()

    sim_name = "Simulation results"
    folder_path = project_root / sim_name
    folder_path.mkdir(parents=True, exist_ok=True)

    now = datetime.now()
    date_time_str = now.strftime("%Y-%m-%d %Hh%Mm%Ss")

    data["project_root"] = str(project_root)
    data["folder_path"] = str(folder_path)
    data["sim_datetime"] = date_time_str

    return data

def create_experiment_folder(
    data: dict[str, Any],
    exp_name: str,
    code_files: list[str] | None = None, 
) -> dict[str, Any]:
    """
    Create the folder structure and metadata for a single experiment run.

    This function creates an experiment-specific directory inside the current
    simulation folder, using the experiment name plus a timestamped subfolder. It
    also creates standard `graphs` and `code` subdirectories, copies selected
    source files into the code snapshot folder when those files exist, sets
    experiment-related paths in the parameter dictionary, writes the parameter file
    for the experiment, and returns the updated dictionary.

    Parameters
    ----------
    data : dict
        Simulation and experiment parameter dictionary. Must already contain
        `folder_path`, `project_root`, and the other keys required by
        `save_parameters()`.
    exp_name : str
        Name of the experiment. This becomes the name of the parent folder under
        the main simulation directory.
    code_files : list of str, optional
        Source files to copy into the experiment's ``code/`` folder. If
        omitted, the ``.py`` files of the ``population_culture`` package
        are copied to ``code/population_culture/``. If a list is supplied,
        the files that exist are copied directly into ``code/``.

    Returns
    -------
    dict
        The input dictionary, updated with `exp_folder_path`, `exp_log_path`,
        `code_folder_path`, `parameters_path`, and `exp_datetime`.

    Notes
    -----
    - The folder structure created is
      `<folder_path>/<exp_name>/<model_name> <timestamp>/`, with `graphs/` and
      `code/` subfolders. If `data` has no `model_name` (or it is empty/falsy),
      the folder name is the bare timestamp.
    - The experiment timestamp, not `exp_name`, is used as the base of the
      final folder name; it is prefixed with `data["model_name"]` when present.
    - `data["exp_datetime"]` stores the bare timestamp string (not the
      folder name), which `return_runtime()` parses.
    - The graph folder is created but is not stored in `data`.
    - The function mutates `data` in place and also returns it.
    """
    now = datetime.now()
    datetime_str = now.strftime("%Y-%m-%d %Hh%Mm%Ss")

    exp_mainfolder_path = os.path.join(data["folder_path"], exp_name)
    os.makedirs(exp_mainfolder_path, exist_ok=True)

    model_name = data.get("model_name")
    folder_name = f"{model_name} {datetime_str}" if model_name else datetime_str

    exp_folder_path = os.path.join(exp_mainfolder_path, folder_name)
    os.makedirs(exp_folder_path, exist_ok=True)

    graph_folder_path = os.path.join(exp_folder_path, "graphs")
    os.makedirs(graph_folder_path, exist_ok=True)

    code_folder_path = os.path.join(exp_folder_path, "code")
    os.makedirs(code_folder_path, exist_ok=True)

    if code_files is None:
        # Copy the model package's source, as a record of the code that ran.
        package = Path(__file__).resolve().parent
        for src in sorted(package.glob("*.py")):
            dst = Path(code_folder_path) / package.name / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    else:
        # Explicit file list: copy the files that exist into code/.
        for file in code_files:
            if os.path.exists(file):
                shutil.copy(file, code_folder_path)

    parameter_path = os.path.join(exp_folder_path, "parameters.json")
    exp_log_path = os.path.join(exp_folder_path, "experiment_log.log")

    data["exp_folder_path"] = exp_folder_path
    data["exp_log_path"] = exp_log_path
    data["code_folder_path"] = code_folder_path
    data["parameters_path"] = parameter_path
    data["exp_datetime"] = datetime_str

    save_parameters(data)
    return data


def save_parameters(data: dict[str, Any]) -> None:
    """
    Save the current experiment parameters to JSON and log a readable summary.

    This function separates management-related fields from model parameters, orders
    both groups alphabetically, writes the resulting parameter snapshot to the
    experiment-specific parameter file and to
    `<project_root>/parameters/last_sim_parameters.json`, and prints a formatted
    summary to both the console and the experiment log.

    Parameters
    ----------
    data : dict
        Parameter dictionary for the current experiment. Must contain at least
        `parameters_path`, `exp_log_path`, `exp_datetime`, `description`, and
        `project_root`.

    Returns
    -------
    None
        This function is used for side effects only.

    Notes
    -----
    - Parameters are divided into management parameters and all remaining keys.
    - Path fields, timestamp fields, `code_files`, and `project_root` are excluded
      from saving and printing.
    - `project_root` is stored in `data` as a string, so it is converted back to a
      `Path` object before path arithmetic is performed.
    - The project-level `parameters` directory is created if needed.
    - The saved JSON preserves grouped ordering by writing an `OrderedDict`.
    - Existing files with the same names are overwritten.
    """
    mgt_params = [
        "code_folder_path",
        "compute_CR_stats",
        "compute_time_series",
        "debug_mode",
        "description",
        "exp_datetime",
        "exp_folder_path",
        "exp_log_path",
        "folder_path",
        "max_processors",
        "failed_cycles_max",
        "parameters_path",
        "plot_time_graphs",
        "print_CR_content",
        "repeat",
        "sim_datetime",
        "sim_name",
    ]

    excluded = [
        "code_files",
        "exp_folder_path",
        "exp_log_path",
        "folder_path",
        "parameters_path",
        "code_folder_path",
        "exp_datetime",
        "sim_datetime",
        "project_root",
    ]

    data_to_save = copy.deepcopy(data)
    params = [key for key in data_to_save.keys() if key not in mgt_params]

    ordered = OrderedDict()

    to_print = "Experiment Start: {}\n".format(data_to_save["exp_datetime"])
    to_print += "Description: {}\n\n\n".format(data_to_save["description"])

    for key in sorted(mgt_params, key=str.lower):
        if key in data_to_save and key not in excluded:
            ordered[key] = data_to_save[key]

            if key != "description":
                to_print += "{}: {}  ".format(key, str(data_to_save[key]))

    to_print += "\n\nExperiment Variables: \n    "

    for key in sorted(params, key=str.lower):
        if key in data_to_save and key not in excluded:
            ordered[key] = data_to_save[key]
            to_print += "{}: {}  ".format(key, str(data_to_save[key]))

    to_print += "\n"

    param_path = Path(data_to_save["parameters_path"]).expanduser().resolve()

    with open(param_path, "w", encoding="utf-8") as json_file:
        json.dump(ordered, json_file, indent=4)

    project_root = Path(data_to_save["project_root"]).expanduser().resolve()
    parameters_dir = project_root / "parameters"
    parameters_dir.mkdir(parents=True, exist_ok=True)

    last_sim_json_path = parameters_dir / "last_sim_parameters.json"

    print(f"Saving last simulation parameters to: {last_sim_json_path}")

    with open(last_sim_json_path, "w", encoding="utf-8") as json_file:
        json.dump(ordered, json_file, indent=4)

    print(to_print)

    with open(data_to_save["exp_log_path"], "a", encoding="utf-8") as file:
        print(to_print, file=file)


def report_end_experiment(file_report: str, data: dict[str, Any]) -> None:
    """
    Write an end-of-experiment summary to the console and experiment log.

    This function builds a short completion report containing the experiment
    description, the reporting file name, the experiment's start time, and the
    elapsed runtime, then writes that report via the `Printer` helper.

    Parameters
    ----------
    file_report : str
        Name of the file or script being reported as the experiment source.
    data : dict
        Experiment dictionary. Must contain `exp_log_path`, `exp_datetime`, and
        `description`.

    Returns
    -------
    None
        This function is used for side effects only.

    Notes
    -----
    Runtime is computed relative to `data["exp_datetime"]`, the start time.
    """
    exp_path = data["exp_log_path"]
    exp_datetime = data["exp_datetime"]
    runtime = return_runtime(exp_datetime)

    report = "\n\nDescription: {}\n".format(data["description"])
    report += "\nExperiment finished: {}".format(file_report)
    report += "\nStarted: {}".format(exp_datetime)
    report += "\nRuntime: {}".format(runtime)
    report += "\n+----------------------------------------------+"

    pt = Printer(exp_path)
    pt.print(report)


def return_runtime(datetime_start: str) -> str:
    """
    Compute the elapsed time since a recorded start timestamp and format it as text.

    This function parses a start time string, compares it with the current system
    time, and returns the elapsed runtime as a human-readable string in hours,
    minutes and seconds.

    Parameters
    ----------
    datetime_start : str
        Start timestamp in the format `"%Y-%m-%d %Hh%Mm%Ss"`.

    Returns
    -------
    str
        Formatted runtime string.

    Notes
    -----
    - Elapsed time is computed with `total_seconds()` so that runtimes longer than
      one day are included correctly.
    - The start time has a resolution of one second, so seconds are reported
      as whole numbers.
    """
    start = datetime.strptime(datetime_start, "%Y-%m-%d %Hh%Mm%Ss")
    end = datetime.now()

    time_difference = end - start
    total_seconds = int(time_difference.total_seconds())

    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return "{} hours, {} minutes, {} seconds".format(hours, minutes, seconds)
