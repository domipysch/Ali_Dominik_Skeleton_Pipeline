"""The images an ilastik project (.ilp) was trained on, and copying a project together with them.

An .ilp is an HDF5 file. Each training image is one 'lane':

    Input Data/infos/lane0000/Raw Data/filePath    e.g. 'crop_000.h5\\data' or 'X:/.../crop_000.h5/data'
                                        __class__   RelativeFilesystemDatasetInfo (relative to the .ilp's folder)
                                                    or FilesystemDatasetInfo (absolute)
                                        location    FileSystem (an outside file) or ProjectInternal (inside the .ilp)

Copying a project with its images keeps it openable in ilastik: the images go next to the copied .ilp and the copy
refers to them relative to itself.
"""
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import h5py

LANES = "Input Data/infos"
ROLE = "Raw Data"
RELATIVE = "RelativeFilesystemDatasetInfo"
# 'file.h5\data' / 'file.h5/data': the file, then the dataset inside it
INTERNAL = re.compile(r"^(.*?\.(?:h5|hdf5|hdf|n5|zarr))[\\/](.+)$", re.IGNORECASE)


@dataclass
class Reference:
    lane: str               # e.g. lane0000
    text: str               # filePath as stored
    file: Path              # the image file (absolute)
    internal: str           # the dataset inside it ('' for e.g. a .tif)
    relative: bool          # stored relative to the .ilp's folder

    @property
    def exists(self):
        return self.file.is_file()


def _text(value):
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)


def references(ilp):
    """The training images of an .ilp that are outside files, in lane order (none if it is no HDF5 file)."""
    ilp = Path(ilp)
    found = []
    if not h5py.is_hdf5(ilp):
        return found
    with h5py.File(ilp, "r") as f:
        if LANES not in f:
            return found
        for lane in sorted(f[LANES]):
            group = f[LANES].get(f"{lane}/{ROLE}")
            if group is None or "filePath" not in group:
                continue
            if "location" in group and _text(group["location"][()]) != "FileSystem":
                continue                                    # stored inside the project: nothing to copy
            text = _text(group["filePath"][()])
            match = INTERNAL.match(text)
            file_text, internal = (match.group(1), match.group(2)) if match else (text, "")
            relative = _text(group["__class__"][()]) == RELATIVE if "__class__" in group else False
            file = Path(file_text)
            if relative or not file.is_absolute():
                file = ilp.parent / file
            found.append(Reference(lane, text, file, internal, relative))
    return found


def copy_project(ilp, target_dir, name="project.ilp"):
    """Copy an .ilp into target_dir as `name`, with the images it was trained on next to it.

    The copy refers to the copied images relative to itself. Images that cannot be found are left as they are in the
    copy (ilastik asks for them when the project is opened; the prediction does not need them).
    Returns (copied: [(source, target)], missing: [Reference]).
    """
    ilp, target_dir = Path(ilp), Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    refs = references(ilp)
    target = target_dir / name
    shutil.copy2(ilp, target)

    copied, missing, names = [], [], {}         # names: source file -> its name in target_dir
    for ref in refs:
        if not ref.exists:
            missing.append(ref)
            continue
        source = ref.file.resolve()
        if source not in names:
            new_name, n = source.name, 1
            while (target_dir / new_name).exists() or new_name == name:     # two images with the same name
                n += 1
                new_name = f"{source.stem}_{n}{source.suffix}"
            shutil.copy2(source, target_dir / new_name)
            copied.append((source, target_dir / new_name))
            names[source] = new_name

    if not names:
        return copied, missing
    with h5py.File(target, "r+") as f:
        for ref in refs:
            if not ref.exists:
                continue
            group = f[LANES][f"{ref.lane}/{ROLE}"]
            new_name = names[ref.file.resolve()]
            _set(group, "filePath", f"{new_name}/{ref.internal}" if ref.internal else new_name)
            _set(group, "__class__", RELATIVE)
    return copied, missing


def _set(group, key, text):
    """Replace a string dataset (ilastik stores them as variable-length strings)."""
    if key in group:
        del group[key]
    group.create_dataset(key, data=text, dtype=h5py.string_dtype("ascii" if text.isascii() else "utf-8"))
