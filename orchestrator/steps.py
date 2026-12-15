"""The pipeline steps: what each one needs (inputs, parameters), how it runs, and what it produces.

The GUI is built from this registry. To add a step or a parameter, add it here.

Every channel of a sample goes through the steps on its own. A run continues one run of an earlier step (its parent);
its inputs are taken from that parent and the runs before it on the same branch.

Script steps run one of the pipeline scripts with a command built from the inputs and parameters.
Manual steps (ilastik training) are done outside the pipeline: the GUI makes their run
folder, shows instructions with the actual paths, and records the result (a file or values the user enters).
"""
import itertools
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np

from .store import CANCELLED, DONE, FAILED, REPO, SCRIPTS, Run, Sample


@dataclass
class Param:
    name: str
    label: str
    type: str = "float"         # int, float, str, choice, file (a path, with a browse button)
    default: Any = None
    help: str = ""
    min: float | None = None
    max: float | None = None
    choices: list | Callable[[], list] | None = None
    sweep: bool = False         # several comma-separated values -> one run per value (all combinations)
    optional: bool = False
    group: str = ""             # parameters of the same group are shown together in one row of their own
    suffixes: tuple = ()        # file: the file types the browse button lists, e.g. (".json",)
    store: bool = True          # False: used while making the run (e.g. a file it copies), not kept in run.json

    def options(self):
        return self.choices() if callable(self.choices) else list(self.choices or [])

    def parse(self, text):
        """Text from the GUI -> list of values (one value unless sweep). Raises ValueError with a readable message."""
        if self.type in ("str", "choice", "file"):
            values = [text if text is not None else ""]
        else:
            parts = [p.strip() for p in str(text if text is not None else "").replace(";", ",").split(",")]
            parts = [p for p in parts if p]
            if not parts:
                if self.optional:
                    return [None]
                raise ValueError(f"{self.label}: a value is needed")
            if len(parts) > 1 and not self.sweep:
                raise ValueError(f"{self.label}: only one value allowed")
            cast = int if self.type == "int" else float
            try:
                values = [cast(p) for p in parts]
            except ValueError:
                raise ValueError(f"{self.label}: '{text}' is not a valid {'whole number' if cast is int else 'number'}")
            for v in values:
                if (self.min is not None and v < self.min) or (self.max is not None and v > self.max):
                    raise ValueError(f"{self.label}: {v} is outside {self.min} .. {self.max}")
        if not self.optional and self.type in ("str", "file") and not values[0]:
            raise ValueError(f"{self.label}: a value is needed")
        return values


@dataclass
class Input:
    name: str
    label: str
    steps: list[str] = field(default_factory=list)  # the nearest run of these steps on the branch is the input
    pattern: str = "*.h5"           # glob in that run's folder: which files / folders can be chosen
    exclude: str | None = None      # glob of files to leave out, e.g. the low-res copies
    kind: str = "file"              # file: a file or folder of a run; ims: the sample's .ims; values: a manual run's results
    fills: dict = field(default_factory=dict)   # kind values: {param name: result name} filled in as defaults
    optional: bool = False
    help: str = ""


@dataclass
class Context:
    """Everything a step needs to build its command, instructions, checks."""
    sample: Sample
    run_dir: Path
    params: dict
    inputs: dict            # input name -> absolute Path (None if an optional input is not chosen)
    input_runs: dict        # input name -> Run (the run the input comes from)
    channel: int | None = None
    parent: Run | None = None


@dataclass
class Step:
    key: str
    number: str
    folder: str
    title: str
    kind: str                       # script or manual
    summary: str                    # one line, shown in tables
    description: str = ""           # markdown
    script: str | None = None
    inputs: list[Input] = field(default_factory=list)
    params: list[Param] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)   # globs that must exist after a successful run
    command: Callable[[Context], list] | None = None
    label: Callable[[Context], str] = lambda ctx: ""   # folder name suffix, e.g. low40_high120
    validate: Callable[[Context], str | None] = lambda ctx: None      # error message, or None
    warnings: Callable[[Context], list] = lambda ctx: []              # shown before running, does not block
    # Manual steps
    instructions: Callable[[Context], str] | None = None           # markdown with the actual paths
    results: list[Param] = field(default_factory=list)               # values the user enters when done
    prepare: Callable[[Context], None] | None = None                 # e.g. write a config into the run folder
    check_done: Callable[[Run], str | None] = lambda run: None       # error message if not really done
    tools: list[str] = field(default_factory=list)                   # buttons: ilastik, napari, folder
    optional: bool = False          # the pipeline can go on without it
    once: bool = False              # one run per parent: nothing that changes the result can be set, so a second
                                    # run after the same parent would be the same
    coming_soon: bool = False       # shown in the pipeline, but cannot be started (or imported) yet
    # A side step (Manual edit): offered with its own '+' after the step before it, but nothing waits for it, the next
    # step can continue that step directly. When it is done, the later steps take their input from it.
    extra: bool = False
    edit_layer: str = ""            # Manual edit: how its input opens in napari, image or labels
    # What the run is made with beyond its stored parameters (e.g. the contents of a copied config): kept in run.json
    # as "fingerprint", so that a run with the same parameters but another config is not taken for the same run
    fingerprint: Callable[[Context], Any] | None = None
    config_file: str | None = None  # a file in the run folder shown in the run's "Config" tab

    @property
    def manual(self):
        return self.kind == "manual"

    def stored_params(self, params):
        """The parameters kept in run.json (without those only used while making the run)."""
        kept = {p.name for p in self.params if p.store}
        return {name: value for name, value in params.items() if name in kept}

    def describe(self, run):
        """Short text for a run in tables: its parameters / results ('' if it has none)."""
        return run.id.split("_", 1)[1] if "_" in run.id else ""


# ---------------------------------------------------------------------------------------------------------------------
# Helpers

def script(name, *args):
    return [sys.executable, str(SCRIPTS / name), *map(str, args)]


def read_voxel_size(path, dataset="data"):
    try:
        with h5py.File(path, "r") as f:
            value = f[dataset].attrs.get("element_size_um")
        return None if value is None else [round(float(v), 4) for v in value]
    except (OSError, KeyError):
        return None


def fmt(v):
    """1.2 -> '1.2', 2.0 -> '2' (for folder names)."""
    return f"{v:g}"


def find_ilastik():
    import glob
    for pattern in (r"C:\Program Files\ilastik-*\ilastik.exe", r"C:\Program Files (x86)\ilastik-*\ilastik.exe"):
        hits = sorted(glob.glob(pattern))
        if hits:
            return Path(hits[-1])
    return None


def recipe_path(text):
    """The recipe parameter (a path, maybe pasted with quotes) -> its file."""
    return Path(str(text).strip().strip('"'))


def code(path):
    return f"`{path}`"


# ---------------------------------------------------------------------------------------------------------------------
# Step functions

def convert_validate(ctx):
    lo, hi = ctx.params.get("lo"), ctx.params.get("hi")
    if (lo is None) != (hi is None):
        return "8-bit window: give both LO and HI, or neither"
    if lo is not None and hi <= lo:
        return "8-bit window: HI must be larger than LO"


def convert_command(ctx):
    cmd = script("01_convert.py", "--input", ctx.inputs["ims"], "--output", ctx.run_dir / "converted.h5",
                 "--channel", ctx.channel)
    if ctx.params.get("lo") is not None:
        cmd += ["--range", ctx.channel, ctx.params["lo"], ctx.params["hi"]]
    return [str(c) for c in cmd]


def ilastik_predict_command(ctx):
    cmd = script("03_run_ilastik_headless.py", "--project", ctx.inputs["project"], "--input", ctx.inputs["h5"],
                 "--output", ctx.run_dir / "prob.h5")
    if ctx.params.get("ilastik"):
        cmd += ["--ilastik", ctx.params["ilastik"]]
    return cmd


def ilastik_predict_validate(ctx):
    exe = ctx.params.get("ilastik")
    if exe and not Path(exe).is_file():
        return f"ilastik.exe not found: {exe}"
    if not exe and find_ilastik() is None:
        return "No ilastik found in C:\\Program Files: give the path to ilastik.exe"


def ilastik_predict_warnings(ctx):
    """The classifier should run on data of the same voxel size it was trained on."""
    warnings = []
    project_run = ctx.input_runs.get("project")
    if project_run is None or ctx.inputs.get("h5") is None:
        return warnings
    crops_meta = None
    crops = project_run.input_paths().get("crops")
    if crops is not None and (crops / "meta.json").is_file():
        crops_meta = json.loads((crops / "meta.json").read_text(encoding="utf-8"))
    trained = crops_meta and crops_meta.get("voxel_size_um")
    current = read_voxel_size(ctx.inputs["h5"])
    if trained and current and any(abs(a - b) > 1e-3 for a, b in zip(trained, current)):
        warnings.append(f"The classifier was trained on crops with voxel size {[round(v, 4) for v in trained]} µm, "
                        f"but this input has {current} µm. Train on crops of the same resolution as the input.")
    return warnings


def crops_command(filetype):
    def command(ctx):
        cmd = script("02_generate_crops.py", "--input", ctx.inputs["h5"], "--ims", ctx.inputs["ims"],
                     "--output", ctx.run_dir / "crops", "--n-crops", ctx.params["n_crops"],
                     "--output_filetype", ctx.params.get("filetype", filetype))
        if ctx.params.get("min_tissue_fraction") is not None:
            cmd += ["--min-tissue-fraction", ctx.params["min_tissue_fraction"]]
        if all(ctx.params.get(f"crop_{axis}") is not None for axis in "zyx"):
            cmd += ["--crop-shape", *(ctx.params[f"crop_{axis}"] for axis in "zyx")]
        return cmd
    return command


CROP_DEFAULT = (200, 500, 500)      # the default of 02_generate_crops.py --crop-shape (z, y, x)


def tissue_param():
    """Minimum fraction of a crop inside the tissue mask (02_generate_crops.py --min-tissue-fraction)."""
    return Param("min_tissue_fraction", "Min. tissue fraction (0-1)", "float", 0.9, min=0, max=1,
                 help="A crop needs at least this fraction of its volume inside the tissue mask")


def crop_params():
    """Size of each crop in voxels, z / y / x."""
    return [Param(f"crop_{axis}", f"Crop size {axis} (voxels)", "int", default, min=1, group="crop size",
                  help=f"Size of each crop along {axis}, in voxels of the input volume")
            for axis, default in zip("zyx", CROP_DEFAULT)]


def crops_label(ctx, tissue=False):
    """n5, plus t0.7 for the tissue fraction and the crop size if it is not the default: n5_t0.7_100x300x300."""
    label = f"n{ctx.params['n_crops']}"
    if tissue and ctx.params.get("min_tissue_fraction") is not None:
        label += f"_t{fmt(ctx.params['min_tissue_fraction'])}"
    shape = tuple(ctx.params.get(f"crop_{axis}") for axis in "zyx")
    if None not in shape and shape != CROP_DEFAULT:
        label += "_" + "x".join(map(str, shape))
    return label


def threshold_validate(ctx):
    if ctx.params["low"] > ctx.params["high"]:
        return f"low ({ctx.params['low']}) must not be larger than high ({ctx.params['high']})"


def ilastik_training_instructions(ctx):
    crops = ctx.inputs.get("crops")
    return f"""
1. Open **ilastik** (button below) and create a new **Pixel Classification** project.
2. **Input Data → Raw Data → Add New… → Add separate Image(s)**: select all `crop_*.h5` in
   {code(crops)}
   (ilastik reads the voxel size from the files).
3. **Feature Selection**: select the features (all sigmas up to 10 are a good start).
4. **Training**: the **first label must be the foreground** (vessels), the second the background.
   The prediction step keeps only the probability of the first label.
5. Save the project into this run's folder as:
   {code(ctx.run_dir / 'project.ilp')}
   (or save it elsewhere and import it with the field below).
6. Press **Mark as done**.

Train on crops of the same resolution (isotropic or not) as the volume you will predict on.
"""


def ilastik_training_done(run):
    if not list(run.path.glob("*.ilp")):
        return f"No .ilp project in {run.path}"


def maskel_source():
    """Where the installed maskel comes from: 'git <url>@<commit>' for a git install, else its version."""
    from importlib import metadata
    try:
        dist = metadata.distribution("maskel")
    except metadata.PackageNotFoundError:
        return None
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    vcs = direct.get("vcs_info")
    if vcs:
        return f"git {direct['url']}@{vcs['commit_id']} ({vcs.get('requested_revision', '')})"
    return f"maskel {dist.version}" + (f" ({direct['url']})" if direct.get("url") else "")


def branch_voxel_size(ctx, input_name="mask"):
    """(voxel size, where it comes from) of an input: its own element_size_um, else that of the nearest .h5 of the
    same shape earlier on the branch (runs imported from outside the GUI may lack it, e.g. an ilastik prediction
    made by hand). (None, None) if there is none."""
    path = ctx.inputs.get(input_name)
    if path is None:
        return None, None
    voxel = read_voxel_size(path)
    if voxel is not None:
        return voxel, None
    try:
        with h5py.File(path, "r") as f:
            shape = f["data"].shape
    except (OSError, KeyError):
        return None, None
    for run in reversed(chain(ctx.parent)) if ctx.parent else []:
        for candidate in sorted(run.path.glob("*.h5")):
            try:
                with h5py.File(candidate, "r") as f:
                    data = f["data"]
                    if data.shape == shape and "element_size_um" in data.attrs:
                        voxel = [round(float(v), 4) for v in data.attrs["element_size_um"]]
                        return voxel, candidate
            except (OSError, KeyError):
                continue
    return None, None


def maskel_recipe(ctx):
    """The recipe the run uses: the chosen file, with the voxel size of the mask filled in as spacing."""
    recipe = json.loads(recipe_path(ctx.params["recipe"]).read_text(encoding="utf-8"))
    voxel, _ = branch_voxel_size(ctx)
    if voxel is not None:
        recipe["spacing"] = voxel
    return recipe


def maskel_prepare(ctx):
    """Copy the recipe into the run folder (the run keeps only this copy, not where it came from) and note which
    maskel runs it (the git commit, as maskel is installed from GitHub)."""
    (ctx.run_dir / "maskel_recipe.json").write_text(json.dumps(maskel_recipe(ctx), indent=2), encoding="utf-8")
    (ctx.run_dir / "maskel_version.txt").write_text(f"{maskel_source()}\n", encoding="utf-8")


def maskel_tile_shape(ctx):
    """The tile shape text -> CLI values: [] (no tiling), ['auto'] or one or three whole numbers."""
    text = (ctx.params.get("tile_shape") or "").replace(",", " ").split()
    if text == ["auto"] or not text:
        return text
    if len(text) not in (1, 3) or not all(t.isdigit() and int(t) > 0 for t in text):
        raise ValueError("Tile shape: 'auto', one whole number or three (z y x)")
    return text


def maskel_validate(ctx):
    if maskel_source() is None:
        return "maskel is not installed: pip install -r requirements.txt"
    recipe = recipe_path(ctx.params["recipe"])
    if not recipe.is_absolute() or recipe.suffix.lower() != ".json" or not recipe.is_file():
        return f"Recipe not found (a .json file): {recipe}"
    try:
        from maskel.config import load_pipeline_config
        load_pipeline_config(recipe)
    except Exception as error:      # anything maskel would fail on
        return f"Recipe {recipe.name}: {error}"
    try:
        tile = maskel_tile_shape(ctx)
    except ValueError as error:
        return str(error)
    if tile == ["auto"] and ctx.params.get("max_diameter") is None:
        return "Largest diameter (needed with tile shape 'auto'): a value is needed"


def maskel_warnings(ctx):
    if ctx.inputs.get("mask") is None:
        return []
    recipe = recipe_path(ctx.params["recipe"])
    spacing = json.loads(recipe.read_text(encoding="utf-8")).get("spacing")
    voxel, source = branch_voxel_size(ctx)
    if voxel is None:
        return [f"Neither the mask nor an earlier run on this branch has a voxel size (element_size_um): maskel uses "
                f"the spacing of the recipe, {spacing}"]
    warnings = []
    if source is not None:
        where = "/".join(source.parts[-3:])        # e.g. 05_gaussian/001_s0-1.2-1.2/smoothed.h5
        warnings.append(f"The mask has no voxel size; using {voxel} µm (z, y, x) of {where}, earlier on this branch")
    # The recipe's spacing is replaced by the voxel size; if they differ, the recipe may have been tuned for another
    # resolution (lengths such as min_spur_length and max_hole_diameter are in µm)
    if spacing is not None and (len(spacing) != len(voxel)
                                or any(abs(float(a) - b) > 1e-3 for a, b in zip(spacing, voxel))):
        warnings.append(f"The recipe {recipe.name} has spacing {[float(v) for v in spacing]}, the mask {voxel} µm "
                        f"(z, y, x): the run uses the mask's. Check that the recipe's lengths (in µm) suit it")
    return warnings


def maskel_command(ctx):
    cmd = [sys.executable, "-m", "maskel.cli", "run", "--input", ctx.inputs["mask"], "--dataset", "data",
           "--config", ctx.run_dir / "maskel_recipe.json", "--out", ctx.run_dir / "output",
           "--jobs", ctx.params.get("jobs") or 1]
    tile = maskel_tile_shape(ctx)
    if tile:
        cmd += ["--tile-shape", *tile]
    if ctx.params.get("max_diameter") is not None:
        cmd += ["--max-diameter", ctx.params["max_diameter"]]
    return cmd


def maskel_label(ctx):
    """lymphatics for maskel_recipe_lymphatics.json (tiling and jobs do not change the result)."""
    return recipe_path(ctx.params["recipe"]).stem.removeprefix("maskel_recipe_")


EDIT_SUFFIXES = (".h5", ".tif", ".tiff")


def edit_input(run):
    """The file a Manual edit run edits (absolute Path, or None)."""
    entry = run.data.get("inputs", {}).get("h5") or {}
    return run.sample.path / entry["path"] if entry.get("path") else None


def edited_file(run):
    """The edited copy in a Manual edit run's folder: it has the input's name, so the later steps find it."""
    source = edit_input(run)
    return run.path / source.name if source is not None else None


def read_image(path):
    """An .h5 (its 'data', or its only dataset) or .tif as an array-like with .shape and .dtype: (array, close)."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        return tifffile.imread(path), lambda: None     # whole (a memory map would keep the file locked on Windows)
    f = h5py.File(path, "r")
    if "data" in f:
        return f["data"], f.close
    found = [obj for obj in f.values() if isinstance(obj, h5py.Dataset) and obj.ndim >= 2]
    if len(found) != 1:
        f.close()
        raise ValueError(f"{path.name}: expected a dataset 'data' (or a single image), found {len(found)} datasets")
    return found[0], f.close


def save_edit(run, source):
    """Copy the hand-edited file into the run folder, under the input's name and in the input's layout ('data',
    chunks, compression, attributes such as element_size_um). Checks that it has the input's shape. Returns a short
    description of what was done; raises ValueError."""
    source = recipe_path(source)
    reference = edit_input(run)
    if reference is None or not reference.is_file():
        raise ValueError(f"The input of {run.id} is missing: {reference}")
    if not source.is_absolute() or not source.is_file():
        raise ValueError(f"Not a file: {source}")
    if source.suffix.lower() not in EDIT_SUFFIXES:
        raise ValueError(f"Needs a {', '.join(EDIT_SUFFIXES)} file, not {source.name}")
    target = edited_file(run)
    if source.resolve() == reference.resolve():
        raise ValueError("That is the input itself: choose the edited copy")
    with h5py.File(reference, "r") as f:
        ref = f["data"]
        shape, dtype, chunks, attrs = ref.shape, ref.dtype, ref.chunks, dict(ref.attrs)
        compression, level = ref.compression, ref.compression_opts
    data, close = read_image(source)
    part = target.with_name(target.name + ".part")
    try:
        if tuple(data.shape) != tuple(shape):
            raise ValueError(f"{source.name} has shape {tuple(data.shape)}, the input {tuple(shape)} (z, y, x): "
                             f"an edit must keep the shape")
        # napari saves labels as int32 and the like: back to the input's type if the values fit into it
        out_dtype = data.dtype
        if data.dtype != dtype and dtype.kind in "uib" and data.dtype.kind in "uib":
            top = 1 if dtype.kind == "b" else int(np.iinfo(dtype).max)
            if all(int(data[z:z + 32].max()) <= top and int(data[z:z + 32].min()) >= 0
                   for z in range(0, shape[0], 32)):
                out_dtype = dtype
        step = chunks[0] if chunks else 32
        with h5py.File(part, "w") as f:
            out = f.create_dataset("data", shape=shape, dtype=out_dtype, chunks=chunks or True,
                                   compression=compression or "gzip", compression_opts=level)
            source_attrs = dict(getattr(data, "attrs", {}))
            out.attrs.update(attrs)                     # e.g. element_size_um of the input
            out.attrs.update({k: v for k, v in source_attrs.items() if k != "DIMENSION_LIST"})
            for z in range(0, shape[0], step):
                out[z:z + step] = data[z:z + step]
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    finally:
        close()
    part.replace(target)
    # A copy the user saved into the run folder itself is not needed twice
    if source.parent.resolve() == run.path.resolve() and source.resolve() != target.resolve():
        source.unlink()
    return f"Copied {source.name} into the run as {target.name}"


def edit_done(run):
    target = edited_file(run)
    if target is None or not target.is_file():
        return "Choose the edited copy first: it is copied into the run folder"


def edit_step(key, number, folder, what, steps, pattern, exclude, layer):
    return Step(
        key=key, number=number, folder=folder, title="Manual edit", kind="manual", extra=True, edit_layer=layer,
        summary=f"Optional: fix the {what} by hand (e.g. in napari); the later steps use the edited copy",
        inputs=[Input("h5", what.capitalize(), steps, pattern, exclude=exclude)],
        check_done=edit_done,
    )


# ---------------------------------------------------------------------------------------------------------------------
# The registry, in pipeline order

ims_input = Input("ims", "Imaris file", kind="ims")
VOLUME_STEPS = ["convert", "isotropic", "isotropic_edit"]       # the nearest of these on the branch is the volume

STEP_LIST = [
    Step(
        key="convert", number="1", folder="01_convert", title="Convert to 8-bit .h5", kind="script",
        script="01_convert.py",
        summary="The channel of the .ims -> an 8-bit, chunked, compressed .h5",
        inputs=[ims_input],
        params=[Param("lo", "8-bit window LO (optional)", "int", None, min=0, max=65535, optional=True,
                      help="Maps to 0. Empty: min of the coarsest resolution level"),
                Param("hi", "8-bit window HI (optional)", "int", None, min=0, max=65535, optional=True,
                      help="Maps to 255. Empty: max of the coarsest resolution level")],
        outputs=["converted_channel*.h5"],
        command=convert_command,
        label=lambda ctx: f"{ctx.params['lo']}-{ctx.params['hi']}" if ctx.params.get("lo") is not None else "",
        validate=convert_validate,
    ),
    Step(
        key="isotropic", number="1b", folder="01b_isotropic", title="Resample to isotropic", kind="script",
        script="01b_downsample_isotropic.py", optional=True,
        summary="Resample y and x to the z voxel size",
        description="Resamples y and x to the z voxel size (anti-aliasing + linear interpolation). Optional: "
                    "decide whether to resample, or to skip it and continue with the full-resolution volume.",
        inputs=[Input("h5", "Volume", ["convert"], "*_channel*.h5"), ims_input],
        outputs=["isotropic.h5"],
        command=lambda ctx: script("01b_downsample_isotropic.py", "--input", ctx.inputs["h5"], "--ims",
                                   ctx.inputs["ims"], "--output", ctx.run_dir / "isotropic.h5"),
    ),
    edit_step("isotropic_edit", "1c", "01c_manual_edit", "volume", ["convert", "isotropic"], "*.h5", "*_res_*",
              "image"),
    Step(
        key="crops_training", number="2", folder="02_crops_training", title="Crops for ilastik training",
        kind="script", script="02_generate_crops.py",
        summary="Random crops from the tissue region, for training ilastik",
        inputs=[Input("h5", "Volume", VOLUME_STEPS, "*.h5", exclude="*_res_*"), ims_input],
        params=[Param("n_crops", "Number of crops", "int", 5, min=1, max=100),
                Param("filetype", "File type", "choice", "h5", choices=["h5", "tif"]),
                tissue_param(),
                *crop_params()],
        outputs=["crops/meta.json"],
        command=crops_command("h5"),
        label=lambda ctx: crops_label(ctx, tissue=True),
    ),
    Step(
        key="ilastik_training", number="3", folder="03_ilastik_training", title="Train ilastik", kind="manual",
        summary="Manual: label foreground / background in the ilastik GUI",
        description="Train a pixel classifier on the training crops. The result is a trained `.ilp` project.",
        inputs=[Input("crops", "Training crops", ["crops_training"], "crops")],
        params=[],
        instructions=ilastik_training_instructions,
        check_done=ilastik_training_done,
        tools=["ilastik", "folder"],
    ),
    Step(
        key="ilastik_prediction", number="4", folder="04_ilastik_prediction", title="ilastik prediction",
        kind="script", script="03_run_ilastik_headless.py", once=True,
        summary="Run the trained classifier headless on the whole volume",
        inputs=[Input("h5", "Volume", VOLUME_STEPS, "*.h5", exclude="*_res_*"),
                Input("project", "Trained project", ["ilastik_training"], "*.ilp")],
        params=[Param("ilastik", "ilastik.exe (empty: newest in C:\\Program Files)", "str", "", optional=True)],
        outputs=["prob.h5"],
        command=ilastik_predict_command,
        validate=ilastik_predict_validate,
        warnings=ilastik_predict_warnings,
    ),
    Step(
        key="gaussian", number="5", folder="05_gaussian", title="Gaussian smoothing", kind="script",
        script="04_apply_gaussian.py",
        summary="Smooth the probability map",
        inputs=[Input("prob", "Probability map", ["ilastik_prediction"], "prob.h5")],
        params=[Param("sigma_z", "Sigma z (voxels)", "float", 0.0, min=0),
                Param("sigma_y", "Sigma y (voxels)", "float", 1.2, min=0),
                Param("sigma_x", "Sigma x (voxels)", "float", 1.2, min=0)],
        outputs=["smoothed.h5"],
        command=lambda ctx: script("04_apply_gaussian.py", "--input", ctx.inputs["prob"],
                                   "--output", ctx.run_dir / "smoothed.h5",
                                   "--sigma_z", ctx.params["sigma_z"], "--sigma_y", ctx.params["sigma_y"],
                                   "--sigma_x", ctx.params["sigma_x"]),
        label=lambda ctx: f"s{fmt(ctx.params['sigma_z'])}-{fmt(ctx.params['sigma_y'])}-{fmt(ctx.params['sigma_x'])}",
    ),
    Step(
        key="crops_viewing", number="6", folder="06_crops_viewing", title="Crops for choosing thresholds",
        kind="script", script="02_generate_crops.py",
        summary="Random crops of the smoothed map, to view in Imaris",
        inputs=[Input("h5", "Smoothed map", ["gaussian"], "smoothed.h5"), ims_input],
        params=[Param("n_crops", "Number of crops", "int", 5, min=1, max=100),
                Param("filetype", "File type", "choice", "tif", choices=["tif", "h5"]),
                tissue_param(),
                *crop_params()],
        outputs=["crops/meta.json"],
        command=crops_command("tif"),
        label=lambda ctx: crops_label(ctx, tissue=True),
    ),
    # Choosing the thresholds (viewing the crops in Imaris) is not a step of its own: the values are entered here.
    # The folders keep their numbers (08_threshold, ...) so that existing projects stay readable.
    Step(
        key="threshold", number="7", folder="08_threshold", title="Hysteresis threshold", kind="script",
        script="05_apply_threshold.py",
        summary="Binary mask: voxels > low connected to a voxel > high",
        inputs=[Input("smoothed", "Smoothed map", ["gaussian"], "smoothed.h5"),
                Input("crops", "Crops", ["crops_viewing"], "crops", optional=True,
                      help="The crops to choose low / high in (not used by the script)")],
        params=[Param("low", "Low (0-255)", "int", None, min=0, max=255),
                Param("high", "High (0-255)", "int", None, min=0, max=255)],
        outputs=["mask.h5"],
        command=lambda ctx: script("05_apply_threshold.py", "--input", ctx.inputs["smoothed"],
                                   "--low", ctx.params["low"], "--high", ctx.params["high"],
                                   "--output", ctx.run_dir / "mask.h5"),
        label=lambda ctx: f"low{ctx.params['low']}_high{ctx.params['high']}",
        validate=threshold_validate,
    ),
    Step(
        key="lcc", number="8", folder="09_largest_component", title="Largest connected component", kind="script",
        script="06_select_lcc.py", once=True,
        summary="Keep only the largest connected component",
        inputs=[Input("mask", "Mask", ["threshold"], "mask.h5")],
        outputs=["lcc.h5"],
        command=lambda ctx: script("06_select_lcc.py", "--input", ctx.inputs["mask"],
                                   "--output", ctx.run_dir / "lcc.h5"),
    ),
    edit_step("lcc_edit", "8b", "09b_manual_edit", "mask", ["lcc"], "lcc*.h5", None, "labels"),
    Step(
        key="maskel", number="9", folder="10_maskel", title="Maskel skeleton", kind="script",
        summary="Skeleton, graph and features with Maskel",
        inputs=[Input("mask", "Largest component", ["lcc", "lcc_edit"], "lcc*.h5")],
        params=[Param("recipe", "Recipe (.json)", "file", "", suffixes=(".json",), store=False,
                      help="A maskel config JSON (e.g. saved from napari-maskel or made with 'maskel init'); "
                           "copied into the run, with the spacing set to the mask's voxel size"),
                Param("tile_shape", "Tile shape", "str", "auto", optional=True, group="tiling",
                      help="Empty: the whole image at once. 'auto', or the tile core size in voxels: one number "
                           "or z y x"),
                Param("max_diameter", "Largest diameter (µm)", "float", None, min=0, optional=True,
                      group="tiling", help="Largest structure diameter; needed with tile shape 'auto'"),
                Param("jobs", "Parallel tiles", "int", 4, min=0, group="tiling",
                      help="Tiles processed at once (0 = all cores); memory grows by about one tile per job")],
        outputs=["output/*_voxels_post.h5"],
        prepare=maskel_prepare,
        command=maskel_command,
        label=maskel_label,
        validate=maskel_validate,
        warnings=maskel_warnings,
        fingerprint=maskel_recipe,
        config_file="maskel_recipe.json",
    ),
]

STEPS = {step.key: step for step in STEP_LIST}


STEP_INDEX = {step.key: i for i, step in enumerate(STEP_LIST)}
DEAD = (FAILED, CANCELLED)      # such runs do not continue a branch (a retry replaces them)


# ---------------------------------------------------------------------------------------------------------------------
# Branches: the runs of a channel form a tree (each run continues its parent)

def chain(run):
    """The runs from the first step of the branch to this run (inclusive)."""
    out = []
    while run is not None:
        out.append(run)
        run = run.parent
    return out[::-1]


@dataclass
class Branch:
    channel: int
    runs: list                      # first step .. last run of the branch, one run per step done on it
    attempt: Run | None = None      # newest failed / cancelled try of the next step (shown, but no branch of its own)

    @property
    def leaf(self):
        return self.runs[-1] if self.runs else None

    @property
    def key(self):
        """Identifies the branch: the path of its last run ('' for a channel without runs)."""
        return self.leaf.rel_path if self.leaf else ""

    def run_of(self, step_key):
        return next((run for run in self.runs if run.data["step"] == step_key), None)


def branches(sample, channel, runs=None):
    """All branches of a channel (one per leaf of its tree of runs), depth first, oldest first.

    Failed and cancelled runs do not make branches: a retry with the same settings replaces them.
    """
    runs = runs if runs is not None else sample.runs(channel=channel)
    live = [run for run in runs if run.status not in DEAD]
    live_paths = {run.rel_path for run in live}
    by_parent, attempts = {}, {}
    order = lambda run: (STEP_INDEX.get(run.data["step"], 99), run.data.get("created", ""), run.id)
    for run in sorted(live, key=order):
        parent = run.parent_path
        by_parent.setdefault(parent if parent in live_paths else None, []).append(run)
    for run in sorted((r for r in runs if r.status in DEAD), key=order):
        attempts[run.parent_path] = run                 # the newest one wins

    found = []

    def walk(run, path):
        children = by_parent.get(run.rel_path, [])
        if not children:
            found.append(Branch(channel, path, attempts.get(run.rel_path)))
        for child in children:
            walk(child, path + [child])

    for root in by_parent.get(None, []):
        walk(root, [root])
    if not found:
        found.append(Branch(channel, [], attempts.get(None)))
    return found


def next_steps(run):
    """The steps that can continue a branch ending in this run (None: the start of a channel): the next step, then
    the side steps (Manual edit) right after this one, which it can pass over.

    Nothing until the run is done. An optional step is not passed over: it is run or skipped (see skip_run), an
    explicit decision that stays on the branch.
    """
    if run is None:
        return STEP_LIST[:1]
    if run.status != DONE:
        return []
    later = STEP_LIST[STEP_INDEX[run.data["step"]] + 1:]
    extras = list(itertools.takewhile(lambda step: step.extra, later))
    return later[len(extras):][:1] + extras


def inspect_layers(run):
    """What the Inspect button opens in napari for a done Maskel run: ([(kind, name, path)], [missing names]).

    The volume is the isotropic one of the branch, or the converted one if resampling was skipped; then the mask
    Maskel ran on (the largest component) and Maskel's skeleton."""
    layers, missing = [], []
    volume = branch_volume(run)
    mask = run.input_paths().get("mask")
    skeleton = sorted((run.path / "output").glob("*_voxels_post_mask.h5"))
    for kind, name, path in (("image", "Volume", volume), ("labels", "Mask", mask),
                             ("labels", "Skeleton", skeleton[0] if skeleton else None)):
        if path is not None and Path(path).is_file():
            layers.append((kind, name, Path(path)))
        else:
            missing.append(name)
    return layers, missing


def branch_volume(run):
    """The volume of the branch up to this run: the nearest converted / isotropic / hand-edited one (None if none)."""
    source = next((r for r in reversed(chain(run)) if r.data["step"] in VOLUME_STEPS and not is_skipped(r)
                   and r.status == DONE), None)
    if source is None:
        return None
    files = [p for p in sorted(source.path.glob("*.h5")) if not p.match("*_res_*")]
    return files[0] if files else None


def is_skipped(run):
    return bool(run.data.get("skipped"))


def skip_run(sample, step, channel, parent):
    """Record the decision to skip an optional step: a 'done' run without outputs; the next step continues it.

    Returns the existing skip run if this step was already skipped after this parent.
    """
    from .store import now
    if not step.optional:
        raise ValueError(f"{step.title} cannot be skipped")
    if parent is None or parent.status != DONE or parent.channel != channel:
        raise ValueError("Skipping needs a finished run before it")
    for run in sample.runs(step.key, channel):
        if is_skipped(run) and run.parent_path == parent.rel_path:
            return run
    return sample.new_run(channel, step.key, "skipped", dict(
        status=DONE, skipped=True, parent=parent.rel_path, params={}, inputs={}, results={}, notes="",
        finished=now()))


def parent_for(path, step):
    """The run a new run of this step continues on a branch (path: its runs): the last one of an earlier step."""
    index = STEP_INDEX[step.key]
    earlier = [run for run in path if STEP_INDEX[run.data["step"]] < index]
    return earlier[-1] if earlier else None


# ---------------------------------------------------------------------------------------------------------------------
# Inputs and making runs

def input_options(sample, spec, parent):
    """What can be the input of a new run continuing parent: list of dict(path, run, label).

    The input comes from the nearest run of spec.steps on the branch up to parent. Several options only when that
    run has several matching files (e.g. the full-resolution mask and its downsampled copy).
    path and run are relative to the sample folder (that is what run.json stores).
    """
    if spec.kind == "ims":
        ims = sample.ims
        return [dict(path=sample.data.get("ims"), run=None, label=ims.name)] if ims else []
    # A skipped step made nothing: the input comes from the run before it
    source = next((run for run in reversed(chain(parent)) if run.data["step"] in spec.steps and not is_skipped(run)),
                  None)
    if source is None or source.status != DONE:
        return []
    prefix = f"{source.step.number} · {source.id}"
    if spec.kind == "values":
        return [dict(path=None, run=source.rel_path, label=f"{prefix} ({source.step.describe(source)})")]
    options = []
    for path in sorted(source.path.glob(spec.pattern)):
        if spec.exclude and path.match(spec.exclude):
            continue
        options.append(dict(path=path.relative_to(sample.path).as_posix(), run=source.rel_path,
                            label=f"{prefix} / {path.name}"))
    return options


def make_context(sample, step, params, chosen, run_dir=None, channel=None, parent=None):
    """chosen: {input name: option dict from input_options, or None}."""
    inputs, input_runs = {}, {}
    for spec in step.inputs:
        option = chosen.get(spec.name)
        inputs[spec.name] = sample.path / option["path"] if option and option.get("path") else None
        if option and option.get("run"):
            input_runs[spec.name] = sample.run(option["run"])
    return Context(sample=sample, run_dir=run_dir or Path("<run folder>"), params=params, inputs=inputs,
                   input_runs=input_runs, channel=channel, parent=parent)


def expand_params(step, texts):
    """{param name: text from the GUI} -> list of parameter dicts (more than one when sweeping)."""
    values = {p.name: p.parse(texts.get(p.name)) for p in step.params}
    names = list(values)
    return [dict(zip(names, combo)) for combo in itertools.product(*(values[n] for n in names))]


def check_inputs(step, chosen):
    for spec in step.inputs:
        if not spec.optional and not chosen.get(spec.name):
            return f"Choose an input for '{spec.label}'"


def same_run(run, params, chosen, parent, ctx=None):
    """Was this run made with these parameters from these inputs, continuing this parent? For a step with a
    fingerprint (e.g. the contents of its config), ctx gives the new one to compare."""
    inputs = run.data.get("inputs", {})
    step = run.step
    if step.fingerprint is not None and ctx is not None:
        try:
            if run.data.get("fingerprint") != step.fingerprint(ctx):
                return False
        except (OSError, ValueError):       # e.g. the config is not readable: never the same
            return False
    return (run.params == step.stored_params(params) and run.parent_path == (parent.rel_path if parent else None)
            and all((inputs.get(name) or {}).get("path") == (option or {}).get("path")
                    and (inputs.get(name) or {}).get("run") == (option or {}).get("run")
                    for name, option in chosen.items()))


def create_run(sample, step, params, chosen, channel, parent=None):
    """Make the run folder and run.json. Script runs are 'queued', manual runs 'open'."""
    from .store import OPEN, QUEUED
    if step.coming_soon:
        raise ValueError(f"{step.title} is coming soon: it cannot be started yet")
    if parent is not None and (parent.channel != channel or parent.status != DONE):
        raise ValueError(f"Cannot continue {parent.id}: it is not done or of another channel")
    ctx = make_context(sample, step, params, chosen, channel=channel, parent=parent)
    label = step.label(ctx)
    inputs = {spec.name: dict(path=(chosen.get(spec.name) or {}).get("path"),
                              run=(chosen.get(spec.name) or {}).get("run"))
              for spec in step.inputs if chosen.get(spec.name)}
    data = dict(status=OPEN if step.manual else QUEUED, parent=parent.rel_path if parent else None,
                params=step.stored_params(params), inputs=inputs, results={}, notes="")
    if step.fingerprint is not None:
        data["fingerprint"] = step.fingerprint(ctx)
    run = sample.new_run(channel, step.key, label, data)
    ctx.run_dir = run.path
    if step.prepare:
        step.prepare(ctx)
    if not step.manual:
        run.update(command=[str(c) for c in step.command(ctx)], expected_outputs=step.outputs)
    return run


def run_context(run):
    """Context of an existing run (for its instructions)."""
    chosen = {name: entry for name, entry in run.data.get("inputs", {}).items()}
    return make_context(run.sample, run.step, run.params, chosen, run.path, run.channel, run.parent)
