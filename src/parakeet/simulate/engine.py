#
# parakeet.simulate.engine.py
#
# Copyright (C) 2019 Diamond Light Source and Rosalind Franklin Institute
#
# Author: James Parkhurst
#
# This code is distributed under the GPLv3 license, a copy of
# which is included in the root directory of this package.
#

import hashlib
import logging
import numpy as np
import warnings
from math import sqrt, floor
import parakeet.sample._regions
import parakeet.seeding
from parakeet.engine_check import engine_features, require_engine_features
from collections.abc import Iterable


# Try to input MULTEM
try:
    import multem
except Exception:  # ImportError, or the extension failing to load (no libcuda)
    warnings.warn("Could not import MULTEM")


# Get the logger
logger = logging.getLogger(__name__)

# The width of the Gaussian over which an atom's displaced volume is spread (set_solvent_volume)
SOLVENT_VOLUME_SIGMA_A = 2.0


def defocus_spread(Cc, dEE, dII, dVV):
    """
    From equation 3.41 in Kirkland: Advanced Computing in Electron Microscopy

    The dE, dI, dV are the 1/e half widths or E, I and V respectively

    Args:
        Cc (float): The chromatic abberation
        dEE (float): dE/E, the fluctuation in the electron energy
        dII (float): dI/I, the fluctuation in the lens current
        dVV (float): dV/V, the fluctuation in the acceleration voltage

    Returns:

    """
    return Cc * sqrt((dEE) ** 2 + (2 * dII) ** 2 + (dVV) ** 2)


def defocus_spread_sigma(microscope):
    """
    The defocus spread (A, standard deviation) of the objective lens: the
    lens's defocus_spread_sigma when it is given, otherwise derived from Cc,
    the energy spread and the current and voltage stabilities (Kirkland 3.41,
    1/e half widths, converted to a standard deviation)

    """
    given = getattr(microscope.lens, "defocus_spread_sigma", None)
    if given is not None:
        return float(given)
    return multem.iehwgd_to_sigma(
        defocus_spread(
            microscope.lens.c_c * 1e-3 / 1e-10,  # Convert from mm to A
            microscope.beam.energy_spread,
            microscope.lens.current_spread,
            microscope.beam.acceleration_voltage_spread,
        )
    )


def ice_centre(sample_centre, offset, origin, shift):
    """
    The centre of the sample's ice in the simulation's frame.

    The simulators put each atom at its position, less the shift, plus
    (offset - origin_x, offset - origin_y, 0): the margin and padding widen the
    simulated area laterally and never move anything in z. The ice must move
    the same way. Adding the scalar offset to all three axes, as this did
    before, put the ice slab offset Angstroms out of register with the atoms in
    z: (margin + padding) * pixel_size, 300 A with the default 100 + 100 pixels
    at 1.5 A/px.

    Args:
        sample_centre: The sample centre (x, y, z), A
        offset: The lateral offset of the simulated area, A
        origin: The detector origin (x, y), A
        shift: The shift subtracted from the atom positions (x, y, z), A

    Returns:
        The centre (x, y, z) at which to place the ice

    """
    return (
        np.asarray(sample_centre, dtype=float)
        + np.array([offset, offset, 0.0])
        - np.array([origin[0], origin[1], 0.0])
        - np.asarray(shift, dtype=float)
    )


# The GRF ice model's pixel-area corrections are tabulated for pixel areas up
# to this (A^2). Without the band-limited potential they are used, and beyond
# the table they clamp to its last value with no warning.
MAX_CALIBRATED_ICE_PIXEL_AREA = 4.0


def check_ice_sampling(pixel_size, band_limited, allow_uncalibrated=False):
    """
    Refuse GRF ice at a pixel size its calibration does not cover

    With the band-limited potential on, the ice's mean and variance come from
    the band-limited atoms and its own spectrum at any pixel size, and nothing
    is refused. With it off, they come from correction tables that end at
    MAX_CALIBRATED_ICE_PIXEL_AREA and clamp beyond it, so a coarser pixel
    silently gets the mean and variance of a finer one.

    Args:
        pixel_size: The pixel size (A)
        band_limited: Whether the engine band-limits atomic potentials
        allow_uncalibrated: Warn instead of raising

    Raises:
        ValueError: The pixel is too coarse for the tables, the band-limited
            potential is off, and allow_uncalibrated is False

    """
    area = pixel_size**2
    if band_limited or area <= MAX_CALIBRATED_ICE_PIXEL_AREA:
        return
    message = (
        "GRF ice at %g A/px (pixel area %g A^2): with the band-limited potential "
        "off, the ice model's corrections are tabulated only to %g A^2 and clamp "
        "beyond it, so the ice would get the mean and variance of a %g A/px "
        "pixel. Turn the band-limited potential on (MULTEM_BANDLIMITED_POTENTIAL=1, "
        "the default) or set simulation.allow_uncalibrated_sampling."
        % (
            pixel_size,
            area,
            MAX_CALIBRATED_ICE_PIXEL_AREA,
            sqrt(MAX_CALIBRATED_ICE_PIXEL_AREA),
        )
    )
    if not allow_uncalibrated:
        raise ValueError(message)
    logger.warning(message)


def engine_band_limited():
    """
    Whether the loaded engine band-limits atomic potentials

    An engine without the switch predates the band-limited potential. The
    switch is in python-multem's Python layer and reads an environment
    variable: it cannot tell whether the compiled extension behind it has the
    band-limited tables, so a new Python layer over a stale extension reads as
    on. tools/check_engine.py, which compares the commit the engine was built
    from with the pin, is the check for that.

    """
    function = getattr(multem, "band_limited_potential", None)
    return bool(function()) if function is not None else False


def set_sample_shape(masker, shape, centre):
    """
    Give a masker the sample's shape (cube, cuboid or cylinder) at a centre

    Args:
        masker: A multem.Masker
        shape: The sample's shape dictionary
        centre: The shape's centre in the simulation's frame

    """
    # Set the shape
    if shape["type"] == "cube":
        length = shape["cube"]["length"]
        masker.set_cuboid(
            (
                centre[0] - length / 2,
                centre[1] - length / 2,
                centre[2] - length / 2,
            ),
            (length, length, length),
        )
    elif shape["type"] == "cuboid":
        length_x = shape["cuboid"]["length_x"]
        length_y = shape["cuboid"]["length_y"]
        length_z = shape["cuboid"]["length_z"]
        masker.set_cuboid(
            (
                centre[0] - length_x / 2,
                centre[1] - length_y / 2,
                centre[2] - length_z / 2,
            ),
            (length_x, length_y, length_z),
        )
    elif shape["type"] == "cylinder":
        radius = shape["cylinder"]["radius"]
        if not isinstance(radius, Iterable):
            radius = [radius]
        length = shape["cylinder"]["length"]
        offset_x = shape["cylinder"].get("offset_x", [0] * len(radius))
        offset_z = shape["cylinder"].get("offset_z", [0] * len(radius))
        axis = shape["cylinder"].get("axis", (0, 1, 0))
        masker.set_cylinder(
            (centre[0], centre[1] - length / 2, centre[2]),
            axis,
            length,
            list(radius),
            list(offset_x),
            list(offset_z),
        )


MEDIUM_KEY_ID = "<medium>"


def region_key(region_id):
    """
    A region's key for the engine's keyed random field: 64 bits of the
    SHA-256 of its document id, so it follows the region, not its position

    """
    return int.from_bytes(
        hashlib.sha256(str(region_id).encode("utf-8")).digest()[:8], "little"
    )


def regions_in_columns(regions, centre, rotation, place, extent, slack=1.0):
    """
    The regions whose bounds, turned about the sample centre and placed as the
    masker places them, meet the simulation grid's columns (x in [0, extent[0]],
    y in [0, extent[1]], any z), in document order. A region that misses them
    contributes nothing to any pixel of the image

    """
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_rotvec(rotation)
    c = np.asarray(centre, dtype=float)
    shift = np.asarray(place(np.zeros(3)), dtype=float)
    kept = []
    for r in regions:
        lo, hi = parakeet.sample._regions.bounds(r)
        corners = np.array(
            [
                [x, y, z]
                for x in (lo[0], hi[0])
                for y in (lo[1], hi[1])
                for z in (lo[2], hi[2])
            ]
        )
        p = rot.apply(corners - c) + c + shift
        if (
            p[:, 0].max() >= -slack
            and p[:, 0].min() <= extent[0] + slack
            and p[:, 1].max() >= -slack
            and p[:, 1].min() <= extent[1] + slack
        ):
            kept.append(r)
    return kept


def set_region_shape(masker, region, place, clip_planes=None):
    """
    Give a masker a region's shape (as parakeet.sample._regions.engine_shape
    gives it), clipped by extra half-spaces if any (clip_plan): a clipped
    region is always drawn as a convex set

    Args:
        masker: A multem.Masker
        region: A parakeet.sample._regions.Region
        place: Maps a point in the sample frame to the simulation's frame
        clip_planes: Half-spaces (normal, offset) to clip the region by

    """
    if clip_planes:
        require_engine_features("convex_regions", multem=multem)
        kind, g = "convex", parakeet.sample._regions.clipped_form(region, clip_planes)
    else:
        convex = engine_features(multem)["convex_regions"]
        kind, g = parakeet.sample._regions.engine_shape(region, convex=convex)
    if kind == "convex":
        # place() is a translation t: a plane n . p <= d moves to n . p <= d + n . t
        t = np.asarray(place(np.zeros(3)), dtype=float)

        def planes(f):
            return [
                (*map(float, n), float(d + np.asarray(n) @ t)) for n, d in f["planes"]
            ]

        def quadric(f):
            return (
                [] if f["A"] is None else [float(x) for x in np.asarray(f["A"]).ravel()]
            )

        inner = g["inner"]
        masker.set_convex(
            quadric(g),
            tuple(map(float, place(g["centre"]))),
            planes(g),
            inner is not None,
            quadric(inner) if inner is not None else [],
            (
                tuple(map(float, place(inner["centre"])))
                if inner is not None
                else (0.0, 0.0, 0.0)
            ),
            planes(inner) if inner is not None else [],
        )
        return
    if kind == "box":
        h = g["half_lengths_A"]
        masker.set_cuboid(tuple(place(g["centre_A"] - h)), tuple(2 * h))
    elif kind == "sphere":
        masker.set_sphere(tuple(place(g["centre_A"])), g["radius_A"])
    elif kind == "cylinder":
        a = g["axis"]
        start = place(g["centre_A"] - a * g["length_A"] / 2)
        masker.set_cylinder(
            tuple(start), tuple(a), g["length_A"], [g["radius_A"]], [0.0], [0.0]
        )


# A vacuum region's GRF constants: never drawn (the engine skips a region with
# no density) but its shape is still subtracted from the regions below it
VACUUM_PARAMETERS = {"density": 0.0}


def engine_materials(simulation):
    """
    The materials a sample's regions may name, as dictionaries of GRF constants

    'water' is the ice (simulation.ice_parameters) unless simulation.materials
    defines it.

    """
    materials = {"water": dict(simulation["ice_parameters"])}
    for name, material in (simulation.get("materials") or {}).items():
        materials[name] = dict(material)
    return materials


# Plain ice as a regions document: a water medium filling the sample shape
PLAIN_ICE = {"schema": "parakeet-regions/1", "medium": "water", "regions": []}


def own_constants(ice_parameters):
    """Whether ice parameters set their own mean or variance per molecule"""
    return any(
        ice_parameters.get(k) is not None
        for k in ("mean_constant", "variance_constant")
    )


def set_spectrum_and_constants(p, material):
    """
    Give a multem.IceParameters a material's tabulated spectrum and its mean
    and variance per molecule, where they are set

    """
    table = material.get("spectrum_table")
    if table is not None:
        require_engine_features("spectrum_table", multem=multem)
        p.set_spectrum_table(list(table["q"]), list(table["P"]))
    if (
        material.get("mean_constant") is not None
        or material.get("variance_constant") is not None
    ):
        require_engine_features("ice_m0", multem=multem)
    if material.get("mean_constant") is not None:
        p.m0 = material["mean_constant"]
    if material.get("variance_constant") is not None:
        p.v0 = material["variance_constant"]


def grf_parameters(material):
    """
    A multem.IceParameters from a material's constants

    """
    p = multem.IceParameters()
    for key in ("m1", "m2", "s1", "s2", "a1", "a2", "density"):
        if key in material:
            setattr(p, key, material[key])
    set_spectrum_and_constants(p, material)
    return p


def set_partial_volume(masker, simulation):
    """
    Weight a masker's slice masks by the fraction of each slice inside, if
    simulation.partial_volume_samples asks for it (0, the default, leaves the
    engine's midpoint test, and does not need the feature)

    """
    n = int(simulation.get("partial_volume_samples") or 0)
    if n <= 0:
        return
    require_engine_features("partial_volume", multem=multem)
    masker.set_partial_volume(n)
    logger.info("Partial-volume slice masks: %d sub-slice samples" % n)


def atom_volumes(atoms):
    """
    Each atom's displaced volume (A^3): the atoms' "volume" column, with the
    protein default for atoms that have none (parakeet.sample.default_volumes)

    Returns:
        (volumes, number that took the default)

    """
    d = atoms.data
    v = d["volume"].to_numpy(dtype="float64") if "volume" in d else np.zeros(len(d))
    missing = ~(v > 0)
    if missing.any():
        v = v.copy()
        v[missing] = parakeet.sample.default_volumes(
            d["atomic_number"].to_numpy()[missing]
        )
    return v, int(missing.sum())


def nucleic_atoms(atoms):
    """
    Which atoms are nucleic acid, read from their displaced volumes: an atom's
    volume over its mass is Parakeet's partial specific volume for its class
    (parakeet.sample.VOLUME_CLASSES), with or without its implicit hydrogens,
    so nucleic acid (0.55) and protein or other (0.73) fall apart. Atoms with
    no volume take the protein default. A volume outside both classes' ranges
    is refused

    """
    import gemmi

    vbar_p = parakeet.sample.VOLUME_CLASSES["protein"][0]
    vbar_n, h_n = parakeet.sample.VOLUME_CLASSES["nucleic"]
    k = parakeet.sample.CM3_PER_G_TO_A3_PER_DA
    d = atoms.data
    z = d["atomic_number"].to_numpy()
    mass = np.array([gemmi.Element(int(e)).weight for e in z], dtype="float64")
    v, _ = atom_volumes(atoms)
    ratio = v / (mass * k)
    # nucleic: vbar_n x (1 + h_n m_H / m) at most (the lightest heavy atom, C)
    # (1e-3 relative: atomic weights differ between tables in the 4th digit)
    n_max = vbar_n * (1 + h_n * 1.008 / 12.011) * (1 + 1e-3)
    nucleic = ratio <= n_max
    protein = ratio >= vbar_p * (1 - 1e-3)
    bad = ~(nucleic | protein)
    if bad.any():
        raise ValueError(
            "%d atoms have a volume per mass (%.3g..%.3g) of neither class"
            % (int(bad.sum()), float(ratio[bad].min()), float(ratio[bad].max()))
        )
    return nucleic


def molecule_path_map(
    atoms, shift_x, shift_y, pixel_size, first_pixel, shape, sigma_A=0.0, select=None
):
    """
    The projected molecule volume per pixel (A, a path length along the beam):
    each atom's displaced volume over the pixel area, deposited in the pixel it
    projects into, then spread by a Gaussian of sigma_A (the width over which
    the engine spreads an atom's displaced volume, so the path and the
    displacement agree). Coordinates are shifted by (shift_x, shift_y) into
    the simulation's frame, whose pixel first_pixel is the map's pixel 0. The
    spread reflects at the map's edges, so the total volume is kept

    """
    ny, nx = shape
    if len(atoms.data) == 0:
        return np.zeros(shape, dtype="float32")
    v, _ = atom_volumes(atoms)
    x = atoms.data["x"].to_numpy(dtype="float64") + shift_x
    y = atoms.data["y"].to_numpy(dtype="float64") + shift_y
    if select is not None:
        v, x, y = v[select], x[select], y[select]
    x0 = first_pixel * pixel_size
    H, _, _ = np.histogram2d(
        y,
        x,
        bins=(ny, nx),
        range=((x0, x0 + ny * pixel_size), (x0, x0 + nx * pixel_size)),
        weights=v,
    )
    H = H / pixel_size**2
    if sigma_A > 0:
        import scipy.ndimage

        H = scipy.ndimage.gaussian_filter(H, sigma_A / pixel_size, mode="reflect")
    return H.astype("float32")


def molecule_element_maps(
    atoms, shift_x, shift_y, pixel_size, first_pixel, shape, sigma_A=0.0
):
    """
    Each element's projected areal density (atoms per A^2) over the map, with
    the deposit and spread of molecule_path_map: {atomic number: map}

    """
    out = {}
    if len(atoms.data) == 0:
        return out
    z = atoms.data["atomic_number"].to_numpy()
    ny, nx = shape
    x = atoms.data["x"].to_numpy(dtype="float64") + shift_x
    y = atoms.data["y"].to_numpy(dtype="float64") + shift_y
    x0 = first_pixel * pixel_size
    for e in np.unique(z):
        m = z == e
        H, _, _ = np.histogram2d(
            y[m],
            x[m],
            bins=(ny, nx),
            range=((x0, x0 + ny * pixel_size), (x0, x0 + nx * pixel_size)),
        )
        H = H / pixel_size**2
        if sigma_A > 0:
            import scipy.ndimage

            H = scipy.ndimage.gaussian_filter(H, sigma_A / pixel_size, mode="reflect")
        out[int(e)] = H.astype("float32")
    return out


def set_solvent_volume(masker, atoms, simulation):
    """
    How molecules displace the GRF medium (simulation.solvent_displacement).

    "volume" (the default): each atom displaces its own volume (the atoms'
    "volume" column, from its residue's partial specific volume; atoms with
    none take the protein default), so the medium is fully displaced inside
    molecules and kept outside them, whatever the pixel size. "legacy": the
    engine's original rule, p + (p > 0 ? r/3 : r), which keeps a third of
    the medium inside molecules and removes two thirds in a shell around
    them that grows with the pixel size; kept for regression comparison
    only.

    Args:
        masker: The masker the simulation will use
        atoms: The AtomData exactly as given to the engine (same frame)
        simulation: The simulation config (dict)

    """
    mode = simulation.get("solvent_displacement") or "volume"
    if mode == "legacy":
        return
    if mode != "volume":
        raise ValueError(
            "solvent_displacement must be 'volume' or 'legacy', not %r" % mode
        )
    require_engine_features("solvent_volume", multem=multem)
    sigma = float(simulation.get("solvent_volume_sigma_A") or SOLVENT_VOLUME_SIGMA_A)
    if atoms is None or len(atoms.data) == 0:
        # still the volume rule: no points, the medium unchanged everywhere
        empty = np.zeros(0)
        masker.set_solvent_volume(sigma, empty, empty, empty, empty)
        return
    d = atoms.data
    v, n_default = atom_volumes(atoms)
    masker.set_solvent_volume(
        sigma,
        d["x"].to_numpy(dtype="float64"),
        d["y"].to_numpy(dtype="float64"),
        d["z"].to_numpy(dtype="float64"),
        v,
    )
    logger.info(
        "Solvent displaced by volume: %d atoms, %.4g A^3 (%d with the default), sigma %g A"
        % (len(v), v.sum(), n_default, sigma)
    )


def seed_masker(masker, index, scan, simulation):
    """
    Seed a masker's GRF from the base seed and the image, if a seed is set

    """
    seed = simulation.get("seed")
    if seed is None:
        return
    require_engine_features("grf_seed", multem=multem)
    image_number = int(scan.image_number[index])
    grf_seed = parakeet.seeding.grf_seed(seed, image_number)
    masker.set_seed(grf_seed)
    logger.info(
        "GRF ice seed %d (base seed %d, image %d)" % (grf_seed, seed, image_number)
    )


class SimulationEngine(object):
    """
    A class to encapsulate the multem stuff

    """

    def __init__(
        self,
        device,
        gpu_id,
        microscope,
        slice_thickness,
        margin,
        simulation_type,
        centre=None,
        precision="float",
    ):
        """
        Initialise the simulation engine

        """

        # Save the margin
        self.margin = margin

        # Setup the system configuration
        self.system_conf = self._create_system_configuration(device, gpu_id, precision)

        # Setup the input multislice
        if simulation_type in ["CBED"]:
            self.input = self._create_input_multislice_diffraction(
                microscope, slice_thickness, margin, simulation_type, centre
            )
        else:
            self.input = self._create_input_multislice(
                microscope, slice_thickness, margin, simulation_type, centre
            )

    def _create_system_configuration(self, device, gpu_id, precision="float"):
        """
        Create an appropriate system configuration

        Args:
            device (str): The device to use
            gpu_id (int): The gpu id
            precision (str): The engine's precision, "float" or "double"

        Returns:
            object: The system configuration

        """
        assert device in ["cpu", "gpu"]
        assert precision in ["float", "double"]

        # Initialise the system configuration
        system_conf = multem.SystemConfiguration()

        # Set the precision
        system_conf.precision = precision

        # Set the device
        if device == "gpu":
            if multem.is_gpu_available():
                system_conf.device = "device"
            else:
                system_conf.device = "host"
                warnings.warn("GPU not present, reverting to CPU")
        else:
            system_conf.device = "host"

        # Set the GPU ID
        if gpu_id is not None:
            system_conf.gpu_device = gpu_id

        # Print some output
        logger.info("Simulating using %s" % system_conf.device)

        # Return the system configuration
        return system_conf

    def _create_input_multislice(
        self, microscope, slice_thickness, margin, simulation_type, centre=None
    ):
        """
        Create the input multislice object

        Args:
            microscope (object): The microscope object
            slice_thickness (float): The slice thickness
            margin (int): The pixel margin

        Returns:
            object: The input multislice object

        """

        # Initialise the input and system configuration
        input_multislice = multem.Input()

        # Set simulation experiment
        input_multislice.simulation_type = simulation_type

        # Electron-Specimen interaction model
        input_multislice.interaction_model = "Multislice"
        input_multislice.potential_type = "Lobato_0_12"

        # Potential slicing
        # XXX If this is set to "Planes" then for the ribosome example I found that
        # the simulation would not work well (e.g. The image may have nothing or a
        # single point of intensity and nothing else). Best to keep this set to
        # dz_Proj.
        input_multislice.potential_slicing = "dz_Proj"

        # Electron-Phonon interaction model
        input_multislice.pn_model = "Still_Atom"  # "Frozen_Phonon"
        # input_multislice.pn_model = "Frozen_Phonon"
        input_multislice.pn_coh_contrib = 0
        input_multislice.pn_single_conf = False
        input_multislice.pn_nconf = 50
        input_multislice.pn_dim = 110
        input_multislice.pn_seed = 300_183

        # Set the slice thickness
        input_multislice.spec_dz = slice_thickness

        # Specimen thickness
        input_multislice.thick_type = "Whole_Spec"

        # x-y sampling
        input_multislice.nx = microscope.detector.nx + margin * 2
        input_multislice.ny = microscope.detector.ny + margin * 2
        input_multislice.bwl = False

        # Microscope parameters
        input_multislice.E_0 = microscope.beam.energy
        input_multislice.theta = microscope.beam.theta
        input_multislice.phi = microscope.beam.phi

        # Illumination model
        input_multislice.illumination_model = "Partial_Coherent_Higher_Order"
        input_multislice.temporal_spatial_incoh = "Temporal_Spatial"

        # Condenser lens
        # source spread function
        ssf_sigma = multem.mrad_to_sigma(
            input_multislice.E_0, microscope.beam.illumination_semiangle
        )
        input_multislice.cond_lens_si_sigma = ssf_sigma

        # Objective lens
        input_multislice.obj_lens_m = microscope.lens.m
        input_multislice.obj_lens_c_10 = microscope.lens.c_10
        input_multislice.obj_lens_c_12 = microscope.lens.c_12
        input_multislice.obj_lens_phi_12 = microscope.lens.phi_12
        input_multislice.obj_lens_c_21 = microscope.lens.c_21
        input_multislice.obj_lens_phi_21 = microscope.lens.phi_21
        input_multislice.obj_lens_c_23 = microscope.lens.c_23
        input_multislice.obj_lens_phi_23 = microscope.lens.phi_23
        input_multislice.obj_lens_c_30 = microscope.lens.c_30
        input_multislice.obj_lens_c_32 = microscope.lens.c_32
        input_multislice.obj_lens_phi_32 = microscope.lens.phi_32
        input_multislice.obj_lens_c_34 = microscope.lens.c_34
        input_multislice.obj_lens_phi_34 = microscope.lens.phi_34
        input_multislice.obj_lens_c_41 = microscope.lens.c_41
        input_multislice.obj_lens_phi_41 = microscope.lens.phi_41
        input_multislice.obj_lens_c_43 = microscope.lens.c_43
        input_multislice.obj_lens_phi_43 = microscope.lens.phi_43
        input_multislice.obj_lens_c_45 = microscope.lens.c_45
        input_multislice.obj_lens_phi_45 = microscope.lens.phi_45
        input_multislice.obj_lens_c_50 = microscope.lens.c_50
        input_multislice.obj_lens_c_52 = microscope.lens.c_52
        input_multislice.obj_lens_phi_52 = microscope.lens.phi_52
        input_multislice.obj_lens_c_54 = microscope.lens.c_54
        input_multislice.obj_lens_phi_54 = microscope.lens.phi_54
        input_multislice.obj_lens_c_56 = microscope.lens.c_56
        input_multislice.obj_lens_phi_56 = microscope.lens.phi_56
        input_multislice.obj_lens_inner_aper_ang = microscope.lens.inner_aper_ang
        input_multislice.obj_lens_outer_aper_ang = microscope.lens.outer_aper_ang

        # Do we have a phase plate
        # if microscope.phase_plate:
        #     input_multislice.phase_shift = pi / 2.0

        # defocus spread function
        input_multislice.obj_lens_ti_sigma = defocus_spread_sigma(microscope)

        # zero defocus reference
        if centre is not None:
            input_multislice.cond_lens_zero_defocus_type = "User_Define"
            input_multislice.obj_lens_zero_defocus_type = "User_Define"
            input_multislice.cond_lens_zero_defocus_plane = centre
            input_multislice.obj_lens_zero_defocus_plane = centre
        else:
            input_multislice.cond_lens_zero_defocus_type = "Last"
            input_multislice.obj_lens_zero_defocus_type = "Last"

        # Set the incident wave
        if microscope.beam.incident_wave is not None:
            assert microscope.beam.incident_wave.shape[0] == input_multislice.ny
            assert microscope.beam.incident_wave.shape[1] == input_multislice.nx
            input_multislice.iw_type = "User_Define_Wave"
            input_multislice.iw_psi = microscope.beam.incident_wave.T.flatten()

        # Return the input multislice object
        return input_multislice

    def _create_input_multislice_diffraction(
        self, microscope, slice_thickness, margin, simulation_type, centre=None
    ):
        """
        Create the input multislice object

        Args:
            microscope (object): The microscope object
            slice_thickness (float): The slice thickness
            margin (int): The pixel margin

        Returns:
            object: The input multislice object

        """

        # Initialise the input and system configuration
        input_multislice = multem.Input()

        # Set simulation experiment
        input_multislice.simulation_type = simulation_type

        # Electron-Specimen interaction model
        input_multislice.interaction_model = "Multislice"
        input_multislice.potential_type = "Lobato_0_12"

        # Potential slicing
        # XXX If this is set to "Planes" then for the ribosome example I found that
        # the simulation would not work well (e.g. The image may have nothing or a
        # single point of intensity and nothing else). Best to keep this set to
        # dz_Proj.
        input_multislice.potential_slicing = "dz_Proj"

        # Electron-Phonon interaction model
        input_multislice.pn_model = "Still_Atom"  # "Frozen_Phonon"
        # input_multislice.pn_model = "Frozen_Phonon"
        input_multislice.pn_coh_contrib = 0
        input_multislice.pn_single_conf = False
        input_multislice.pn_nconf = 50
        input_multislice.pn_dim = 110
        input_multislice.pn_seed = 300_183

        # Set the slice thickness
        input_multislice.spec_dz = slice_thickness

        # Specimen thickness
        input_multislice.thick_type = "Whole_Spec"

        # x-y sampling
        input_multislice.nx = microscope.detector.nx + margin * 2
        input_multislice.ny = microscope.detector.ny + margin * 2
        input_multislice.bwl = False

        # Microscope parameters
        input_multislice.E_0 = microscope.beam.energy
        input_multislice.theta = microscope.beam.theta
        input_multislice.phi = microscope.beam.phi

        # Illumination model
        input_multislice.illumination_model = "Partial_Coherent"
        input_multislice.temporal_spatial_incoh = "Temporal_Spatial"

        # Condenser lens
        # source spread (illumination semiangle) function
        ssf_sigma = multem.mrad_to_sigma(
            input_multislice.E_0, microscope.beam.illumination_semiangle
        )
        input_multislice.cond_lens_si_sigma = ssf_sigma

        # Objective lens
        input_multislice.cond_lens_m = microscope.lens.m
        input_multislice.cond_lens_c_10 = microscope.lens.c_10
        input_multislice.cond_lens_c_12 = microscope.lens.c_12
        input_multislice.cond_lens_phi_12 = microscope.lens.phi_12
        input_multislice.cond_lens_c_21 = microscope.lens.c_21
        input_multislice.cond_lens_phi_21 = microscope.lens.phi_21
        input_multislice.cond_lens_c_23 = microscope.lens.c_23
        input_multislice.cond_lens_phi_23 = microscope.lens.phi_23
        input_multislice.cond_lens_c_30 = microscope.lens.c_30
        input_multislice.cond_lens_c_32 = microscope.lens.c_32
        input_multislice.cond_lens_phi_32 = microscope.lens.phi_32
        input_multislice.cond_lens_c_34 = microscope.lens.c_34
        input_multislice.cond_lens_phi_34 = microscope.lens.phi_34
        input_multislice.cond_lens_c_41 = microscope.lens.c_41
        input_multislice.cond_lens_phi_41 = microscope.lens.phi_41
        input_multislice.cond_lens_c_43 = microscope.lens.c_43
        input_multislice.cond_lens_phi_43 = microscope.lens.phi_43
        input_multislice.cond_lens_c_45 = microscope.lens.c_45
        input_multislice.cond_lens_phi_45 = microscope.lens.phi_45
        input_multislice.cond_lens_c_50 = microscope.lens.c_50
        input_multislice.cond_lens_c_52 = microscope.lens.c_52
        input_multislice.cond_lens_phi_52 = microscope.lens.phi_52
        input_multislice.cond_lens_c_54 = microscope.lens.c_54
        input_multislice.cond_lens_phi_54 = microscope.lens.phi_54
        input_multislice.cond_lens_c_56 = microscope.lens.c_56
        input_multislice.cond_lens_phi_56 = microscope.lens.phi_56
        input_multislice.cond_lens_inner_aper_ang = microscope.lens.inner_aper_ang
        input_multislice.cond_lens_outer_aper_ang = microscope.lens.outer_aper_ang

        # Do we have a phase plate
        # if microscope.phase_plate:
        #     input_multislice.phase_shift = pi / 2.0

        # defocus spread function
        input_multislice.obj_lens_ti_sigma = defocus_spread_sigma(microscope)

        # zero defocus reference
        if centre is not None:
            input_multislice.cond_lens_zero_defocus_type = "User_Define"
            input_multislice.obj_lens_zero_defocus_type = "User_Define"
            input_multislice.cond_lens_zero_defocus_plane = centre
            input_multislice.obj_lens_zero_defocus_plane = centre
        else:
            input_multislice.cond_lens_zero_defocus_type = "Last"
            input_multislice.obj_lens_zero_defocus_type = "Last"

        # Set the incident wave
        if microscope.beam.incident_wave is not None:
            assert microscope.beam.incident_wave.shape[0] == input_multislice.ny
            assert microscope.beam.incident_wave.shape[1] == input_multislice.nx
            input_multislice.iw_type = "User_Define_Wave"
            input_multislice.iw_psi = microscope.beam.incident_wave.T.flatten()

        # Return the input multislice object
        return input_multislice

    def ctf(self):
        """
        Simulate the CTF

        """
        return np.array(multem.compute_ctf(self.system_conf, self.input)).T

    def potential(self, out, volume_z0, masker=None):
        """
        Simulate the potential

        """
        # Several regions of material need the engine's multi-region overload
        if isinstance(masker, getattr(multem, "MultiRegionMasker", ())):
            require_engine_features("multi_region_potential", multem=multem)

        # Set the incident wave
        self.input.iw_x = [self.input.spec_lx / 2]
        self.input.iw_y = [self.input.spec_ly / 2]

        margin = self.margin
        slice_thickness = self.input.spec_dz

        def callback(z0, z1, V):
            V = np.array(V)
            zc = (z0 + z1) / 2.0
            index = int(floor((zc - volume_z0) / slice_thickness))
            print(
                "Calculating potential for slice: %.2f -> %.2f (index: %d)"
                % (z0, z1, index)
            )
            # Slices outside the volume (a tilted sample can reach past it) are
            # left out; a negative index would otherwise wrap to the far end
            if 0 <= index < out.data.shape[0]:
                x0 = margin
                y0 = margin
                x1 = V.shape[1] - margin
                y1 = V.shape[0] - margin
                out.data[index, :, :] = V[y0:y1, x0:x1].T

        # Run the simulation
        if masker is not None:
            multem.compute_projected_potential(
                self.system_conf, self.input, masker, callback
            )
        else:
            multem.compute_projected_potential(self.system_conf, self.input, callback)

    def image(self, masker=None):
        """
        Simulate the image

        """
        # Set the incident wave
        self.input.iw_x = [self.input.spec_lx / 2]
        self.input.iw_y = [self.input.spec_ly / 2]

        # Run the simulation
        if masker is not None:
            output_multislice = multem.simulate(self.system_conf, self.input, masker)
        else:
            output_multislice = multem.simulate(self.system_conf, self.input)

        # Get the ideal image data
        # Multem outputs data in column major format. In C++ and Python we
        # generally deal with data in row major format so we must do a
        # transpose here.
        return np.array(output_multislice.data[0].psi_coh).T

    def diffraction_image(self, masker=None):
        """
        Simulate the image

        """
        # Set the incident wave
        # For some reason need this to work with CBED
        self.input.iw_x = [self.input.spec_lx / 2]
        self.input.iw_y = [self.input.spec_ly / 2]

        # Run the simulation
        if masker is not None:
            output_multislice = multem.simulate(self.system_conf, self.input, masker)
        else:
            output_multislice = multem.simulate(self.system_conf, self.input)

        # Get the ideal image data
        # Multem outputs data in column major format. In C++ and Python we
        # generally deal with data in row major format so we must do a
        # transpose here.
        return np.array(output_multislice.data[0].m2psi_tot).T

    def masker(
        self,
        index,
        pixel_size,
        origin,
        offset,
        orientation,
        shift,
        sample,
        scan,
        simulation,
    ):
        """
        Get the masker object for the ice specification

        """

        # Refuse a pixel the ice calibration does not cover
        check_ice_sampling(
            pixel_size,
            engine_band_limited(),
            simulation.get("allow_uncalibrated_sampling", False),
        )

        # A sample with regions of material gets one region per material piece.
        # So does plain ice with its own mean or variance per molecule on an
        # engine whose single-ice path keeps water's: a water medium with no
        # regions draws the same field (bit-identical with water's constants).
        # The engine commit that made the single path honour them is the one
        # that added the spectrum table, so that feature tells them apart
        regions = getattr(sample, "regions", None)
        if (
            regions is None
            and own_constants(simulation["ice_parameters"])
            and not engine_features(multem)["spectrum_table"]
        ):
            regions = PLAIN_ICE
        if regions is not None:
            return self.multi_region_masker(
                index,
                pixel_size,
                origin,
                offset,
                orientation,
                shift,
                sample,
                scan,
                simulation,
                regions=regions,
            )

        # Create the masker
        masker = multem.Masker(self.input.nx, self.input.ny, pixel_size)

        # Set the ice parameters
        ice_parameters = multem.IceParameters()
        ice_parameters.m1 = simulation["ice_parameters"]["m1"]
        ice_parameters.m2 = simulation["ice_parameters"]["m2"]
        ice_parameters.s1 = simulation["ice_parameters"]["s1"]
        ice_parameters.s2 = simulation["ice_parameters"]["s2"]
        ice_parameters.a1 = simulation["ice_parameters"]["a1"]
        ice_parameters.a2 = simulation["ice_parameters"]["a2"]
        ice_parameters.density = simulation["ice_parameters"]["density"]
        set_spectrum_and_constants(ice_parameters, simulation["ice_parameters"])
        masker.set_ice_parameters(ice_parameters)

        # Get the sample centre
        shape = sample.shape
        centre = ice_centre(sample.centre, offset, origin, shift)
        set_sample_shape(masker, shape, centre)

        # Rotate unless we have a single particle type simulation
        if scan.is_uniform_angular_scan:
            masker.set_rotation(centre, (0, 0, 0))
        else:
            masker.set_rotation(centre, orientation)

        # Seed the ice, so the same base seed and image give the same field
        seed_masker(masker, index, scan, simulation)
        set_partial_volume(masker, simulation)

        # Get the masker
        return masker

    def multi_region_masker(
        self,
        index,
        pixel_size,
        origin,
        offset,
        orientation,
        shift,
        sample,
        scan,
        simulation,
        regions=None,
    ):
        """
        Get a multi-region masker for a sample with regions of material
        (the sample's own, unless a regions document is given)

        Each region subtracts every region that outranks it, so each point gets
        the material of the one region that owns it (parakeet.sample._regions);
        the medium fills the sample shape less every region.

        """
        require_engine_features("multi_region_masker", "ice_m0", multem=multem)
        if not simulation["ice"]:
            raise ValueError(
                "The sample has regions of material, which are drawn by the GRF "
                "model: set simulation.ice to true"
            )
        materials = engine_materials(simulation)
        document = sample.regions if regions is None else regions
        # the one code path parakeet.sample.check_regions runs, with this
        # engine's limit and features
        medium, regions, clips, findings = parakeet.sample._regions.render_plan(
            document,
            max_planes=parakeet.sample._regions.engine_max_planes()[0],
            materials=materials,
            convex=engine_features(multem)["convex_regions"],
        )
        if findings:
            raise parakeet.sample._regions.RegionsError(
                parakeet.sample._regions._summary(findings)
            )
        if clips:
            require_engine_features("convex_regions", multem=multem)
        convex = engine_features(multem)["convex_regions"]
        for r in regions:
            # refuses what it cannot render
            if r.id not in clips:
                parakeet.sample._regions.engine_shape(r, convex=convex)
        vacuum = parakeet.sample._regions.VACUUM
        holes = [r.id for r in regions if r.material == vacuum]
        if holes:
            require_engine_features("vacuum_regions", multem=multem)

        # Everything moves with the atoms: the same lateral offset and shift
        def place(point):
            return ice_centre(point, offset, origin, shift)

        # The keyed GRF: each region's field a function of (seed, region key,
        # slice index on a lattice anchored at the sample centre), so regions no
        # column of this image can see are dropped without changing the others'
        keyed = (
            simulation.get("grf_draw", "keyed") == "keyed"
            and engine_features(multem)["keyed_grf"]
            and simulation.get("seed") is not None
        )
        rotation = (0, 0, 0) if scan.is_uniform_angular_scan else orientation
        n_document = len(regions)
        if keyed:
            regions = regions_in_columns(
                regions,
                sample.centre,
                rotation,
                place,
                (self.input.spec_lx, self.input.spec_ly),
            )

        # Slots: the medium (if any) first, then the regions in document order.
        # A region's subtractions name slots, so all slots are fixed first.
        first = 0 if medium == vacuum else 1
        slot = {r.id: first + i for i, r in enumerate(regions)}
        # How each region's partial-volume fraction takes off the regions it
        # subtracts: 'interval' (exact; the default where the engine has it) or
        # 'legacy' (as renders before it, with every outranking region listed)
        composition = simulation.get("region_composition", "interval")
        interval = (
            composition == "interval"
            and engine_features(multem)["interval_composition"]
        )
        if composition == "interval" and not interval:
            logger.warning(
                "region_composition 'interval' needs an engine with it: composing "
                "partial-volume fractions the legacy way instead"
            )
        plan = parakeet.sample._regions.paint_plan(regions, prune=interval)

        def add(region_masker, parameters, subtract, region_id):
            if keyed:
                masker.add_region(
                    region_masker, parameters, subtract, region_key(region_id)
                )
            else:
                masker.add_region(region_masker, parameters, subtract)

        masker = multem.MultiRegionMasker(self.input.nx, self.input.ny, pixel_size)
        if engine_features(multem)["interval_composition"]:
            masker.set_region_composition("interval" if interval else "legacy")
        if medium != vacuum:
            shape_masker = multem.Masker(self.input.nx, self.input.ny, pixel_size)
            set_sample_shape(shape_masker, sample.shape, place(sample.centre))
            add(
                shape_masker,
                grf_parameters(materials[medium]),
                [slot[r.id] for r in regions],
                MEDIUM_KEY_ID,
            )
        for r in regions:
            region_masker = multem.Masker(self.input.nx, self.input.ny, pixel_size)
            set_region_shape(region_masker, r, place, clips.get(r.id))
            material = (
                VACUUM_PARAMETERS if r.material == vacuum else materials[r.material]
            )
            add(
                region_masker,
                grf_parameters(material),
                [slot[other] for other in plan[r.id] if other in slot],
                r.id,
            )

        # Rotate about the sample centre, as the atoms are
        centre = place(sample.centre)
        masker.set_rotation(centre, rotation)

        seed_masker(masker, index, scan, simulation)
        set_partial_volume(masker, simulation)
        if keyed:
            # the lattice through the sample centre (the defocus reference too)
            masker.set_slice_origin(float(centre[2]), float(self.input.spec_dz))
            masker.set_keyed_grf(True)
        elif simulation.get("grf_draw", "keyed") == "keyed":
            logger.warning(
                "grf_draw 'keyed' needs an engine with the keyed field and a "
                "seed: drawing the shared field instead"
            )
        logger.info(
            "Regions: %d, medium %s, %d masker regions; GRF draw %s"
            % (
                len(regions),
                medium,
                masker.num_regions(),
                (
                    "keyed (slice origin %.3f A, %d of %d regions in the columns)"
                    % (float(centre[2]), len(regions), n_document)
                    if keyed
                    else "shared"
                ),
            )
        )
        return masker
