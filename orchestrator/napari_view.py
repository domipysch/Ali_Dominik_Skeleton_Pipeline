"""Opens .h5 volumes in napari as image and labels layers, aligned by their voxel size and read lazily (only the
slices shown are loaded, so full-resolution volumes open quickly):

    python -m orchestrator.napari_view --image "Volume=a.h5" --labels "Mask=b.h5" --labels "Skeleton=c.h5"

--edit "Mask=b.h5": a labels layer loaded into memory, so it can be painted on (File > Save Selected Layer(s)).
Started by the GUI (the Inspect button, a Manual edit's 'Open in napari'), as its own process.
"""
import argparse
import sys

import dask.array as da
import h5py

SKELETON_COLOR = "red"       # the last labels layer (the skeleton): one colour, so it stands out on the mask


def dataset(f):
    """The image in an .h5: 'data' (the pipeline), else its only dataset (e.g. maskel's 'skeleton')."""
    if "data" in f:
        return f["data"]
    found = []
    f.visititems(lambda name, obj: found.append(obj) if isinstance(obj, h5py.Dataset) and obj.ndim >= 2 else None)
    if len(found) != 1:
        raise ValueError(f"{f.filename}: expected one image dataset, found {len(found)}")
    return found[0]


def voxel_size(ds):
    """element_size_um (the pipeline) or spacing (maskel), or None."""
    for name in ("element_size_um", "spacing"):
        if name in ds.attrs:
            return [float(v) for v in ds.attrs[name]]
    return None


def parse_layer(text):
    name, sep, path = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got {text!r}")
    return name, path


def open_viewer(images=(), labels=(), show=True, edit=()):
    """A napari viewer with the images and labels ([(name, path)]) as layers; edit: labels to paint on."""
    layers = []         # (kind, name, dataset), files stay open while napari runs
    for kind, entries in (("image", images), ("labels", labels), ("edit", edit)):
        for name, path in entries:
            layers.append((kind, name, dataset(h5py.File(path, "r"))))
    # One voxel size for all layers (they come from the same branch); a file without one takes the others'
    sizes = [voxel_size(ds) for _, _, ds in layers]
    common = next((s for s in sizes if s is not None), None)

    import napari
    title = ("Edit: " if edit else "Inspect: ") + ", ".join(name for _, name, _ in layers)
    viewer = napari.Viewer(title=title, show=show)
    last_labels = max((i for i, (kind, _, _) in enumerate(layers) if kind == "labels"), default=None)
    for i, ((kind, name, ds), size) in enumerate(zip(layers, sizes)):
        data = da.from_array(ds, chunks=ds.chunks or "auto")
        scale = size or common
        units = "um" if scale is not None else None
        if kind == "image":
            viewer.add_image(data, name=name, scale=scale, units=units,
                             contrast_limits=(0, 255) if ds.dtype == "uint8" else None)
        elif kind == "edit":       # in memory (a lazy array cannot be painted on), selected for painting
            layer = viewer.add_labels(ds[()], name=name, scale=scale, units=units, opacity=0.6)
            viewer.layers.selection.active = layer
        elif i == last_labels:      # the thin skeleton: on top, opaque, in one colour
            from napari.utils.colormaps import DirectLabelColormap
            viewer.add_labels(data, name=name, scale=scale, units=units, opacity=1.0,
                              colormap=DirectLabelColormap(color_dict={None: SKELETON_COLOR, 0: "transparent"}))
        else:       # e.g. the mask: see-through, without hiding what lies behind it in 3D
            viewer.add_labels(data, name=name, scale=scale, units=units, opacity=0.5,
                              blending="translucent_no_depth")
    viewer.canvas.overlays["scale_bar"].visible = common is not None
    return viewer


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m orchestrator.napari_view")
    parser.add_argument("--image", action="append", type=parse_layer, default=[], metavar="NAME=PATH")
    parser.add_argument("--labels", action="append", type=parse_layer, default=[], metavar="NAME=PATH")
    parser.add_argument("--edit", action="append", type=parse_layer, default=[], metavar="NAME=PATH")
    args = parser.parse_args(argv)
    open_viewer(args.image, args.labels, edit=args.edit)
    import napari
    napari.run()


if __name__ == "__main__":
    sys.exit(main())
