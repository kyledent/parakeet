#
# parakeet.config.py
#
# Copyright (C) 2019 Diamond Light Source and Rosalind Franklin Institute
#
# Author: James Parkhurst
#
# This code is distributed under the GPLv3 license, a copy of
# which is included in the root directory of this package.
#
import math
import copy
import logging
import os
import yaml

from enum import Enum
from pydantic import ConfigDict, BaseModel as PydanticBaseModel
from pydantic import Field
from pydantic import field_validator, model_validator
from typing import Any
from typing import Dict
from typing import List
from typing import Literal
from typing import Optional
from typing import Tuple
from typing import Union

# Get the logger
logger = logging.getLogger(__name__)


def temp_directory():
    """
    Returns:
        str: A temp directory for working in

    """
    return "_parakeet"


class BaseModel(PydanticBaseModel):
    """
    Create a custom base to define desired behaviour

    """

    model_config = ConfigDict(use_enum_values=True, extra="forbid")


class Auto(str, Enum):
    """
    An enumeration just containing auto

    """

    auto = "auto"


class ShapeType(str, Enum):
    """
    An enumeration of sample shape types

    """

    cube = "cube"
    cuboid = "cuboid"
    cylinder = "cylinder"


class Cube(BaseModel):
    """
    A model of a cubic sample shape

    """

    length: float = Field(0, description="The cube side length (A)", gt=0)


class Cuboid(BaseModel):
    """
    A model of a cuboid sample shape

    """

    length_x: float = Field(0, description="The cuboid X side length (A)", gt=0)
    length_y: float = Field(0, description="The cuboid Y side length (A)", gt=0)
    length_z: float = Field(0, description="The cuboid Z side length (A)", gt=0)


class Cylinder(BaseModel):
    """
    A model of a cylindrical sample shape

    """

    length: float = Field(0, description="The cylinder length (A)", gt=0)

    radius: Union[float, List[float]] = Field(
        0, description="The cylinder radius (A)", gt=0
    )

    axis: Tuple[float, float, float] = Field(
        (0, 1, 0), description="The axis of the cylinder"
    )

    offset_x: Optional[List[float]] = Field(
        None, description="The x offset as a function of cylinder y position"
    )

    offset_z: Optional[List[float]] = Field(
        None, description="The z offset as a function of cylinder y position"
    )


class Shape(BaseModel):
    """
    A model to describe the sample shape

    """

    type: ShapeType = Field("cube", description="The shape of the sample")

    cube: Cube = Field(
        Cube(length=1000),
        description="The parameters of the cubic sample (only used if type == cube)",
    )

    cuboid: Cuboid = Field(
        Cuboid(length_x=1000, length_y=1000, length_z=1000),
        description=(
            "The parameters of the cuboid sample (only used if type == " "cuboid)"
        ),
    )

    cylinder: Cylinder = Field(
        Cylinder(length=1000, radius=500),
        description=(
            "The parameters of the cylindrical sample (only used if type == "
            "cylinder)"
        ),
    )

    margin: Tuple[float, float, float] = Field(
        (0, 0, 0),
        description=(
            "The shape margin used to define how close to the edges particles "
            "should be placed (A)"
        ),
    )


class MoleculePose(BaseModel):
    """
    A model to describe a molecule position and orientation

    """

    position: Optional[Tuple[float, float, float]] = Field(
        None,
        description=(
            "The molecule position (A, A, A). Setting this to null or an "
            "empty list will cause parakeet to give a random position. "
            "The position is given in [x y z] order. "
        ),
        examples=[
            "position: null # Assign random position",
            "position: [] # Assign random position",
            "position: [1, 2, 3] # Assign known position",
        ],
    )

    orientation: Optional[Tuple[float, float, float]] = Field(
        None,
        description=(
            "The molecule orientation defined as a rotation vector where "
            "the direction of the vector gives the rotation axis and the "
            "magnitude of the vector gives the rotation angle in radians. Setting "
            "this to null or an empty list will cause parakeet to give a random "
            "orientation. The axis is given in [x, y, z] order."
        ),
        examples=[
            "orienation: null # Assign random orienation",
            "orienation: [] # Assign random orienation",
            "orienation: [1, 2, 3] # Assign known orienation",
        ],
    )


class CoordinateFile(BaseModel):
    """
    A model to describe a local coordinate file

    """

    filename: Optional[str] = Field(
        None, description="The filename of the atomic coordinates to use (*.pdb, *.cif)"
    )

    assembly_index: int = Field(
        0,
        description=(
            "The assembly index to use for the given assembly index to be applied "
            "This is only used if the filename is set and the file contains "
            "multiple assemblies. If the file does not contain multiple assemblies "
            "then this will be ignored."
        ),
    )

    recentre: bool = Field(True, description="Recentre the coordinates")

    scale: float = Field(1, description="Scale the coordinates x' = x * scale")

    position: Optional[Tuple[float, float, float]] = Field(
        None,
        description=(
            "The model position (A, A, A). "
            "If recentre if set then the model will be centred on the given position. "
            "If recentre if not set then the model will be translated by the given position. "
        ),
        examples=[
            "position: null # Assign [0, 0, 0] position",
            "position: [1, 2, 3] # Assign known position",
        ],
    )

    orientation: Optional[Tuple[float, float, float]] = Field(
        None,
        description=(
            "The model orientation defined as a rotation vector where "
            "the direction of the vector gives the rotation axis and the "
            "magnitude of the vector gives the rotation angle in radians. Setting "
            "this to null or an empty list will cause parakeet to give a zero orientation"
        ),
        examples=[
            "orienation: null # Assign [0, 0, 0] orienation",
            "orienation: [1, 2, 3] # Assign known orienation",
        ],
    )


class LocalMolecule(BaseModel):
    """
    A model to describe a local molecule and its instances

    """

    filename: str = Field(
        description="The filename of the atomic coordinates to use (*.pdb, *.cif)"
    )

    assembly_index: int = Field(
        0,
        description=(
            "The assembly index to use for the given assembly index to be applied "
            "This is only used if the filename is set and the file contains "
            "multiple assemblies. If the file does not contain multiple assemblies "
            "then this will be ignored."
        ),
    )

    instances: Union[int, List[MoleculePose]] = Field(
        1,
        description=(
            "The instances of the molecule to put into the sample model. This "
            "field can be set as either an integer or a list of MoleculePose "
            "objects. If it is set to an integer == 1 then the molecule will be "
            "positioned in the centre of the sample volume; any other integer "
            "will result in the molecules being positioned at random positions "
            "and orientations in the volume. If a list of MoleculePose objects "
            "is given then an arbitrary selection of random and assigned "
            "positions and poses can be set"
        ),
        examples=[
            "instances: 1 # Position 1 molecule at the centre of the sample volume",
            "instances: 10 # Position 10 molecules at random",
            "instances: [ { position: [1, 2, 3], orientation: [4, 5, 6] } ]",
        ],
    )


class PDBMolecule(BaseModel):
    """
    A model to describe a PDB molecule and its instances

    """

    id: str = Field(
        description="The PDB ID of the atomic coordinates to use (*.pdb, *.cif)"
    )

    instances: Union[int, List[MoleculePose]] = Field(
        1,
        description=(
            "The instances of the molecule to put into the sample model. This "
            "field can be set as either an integer or a list of MoleculePose "
            "objects. If it is set to an integer == 1 then the molecule will be "
            "positioned in the centre of the sample volume; any other integer "
            "will result in the molecules being positioned at random positions "
            "and orientations in the volume. If a list of MoleculePose objects "
            "is given then an arbitrary selection of random and assigned "
            "positions and poses can be set"
        ),
        examples=[
            "instances: 1 # Position 1 molecule at the centre of the sample volume",
            "instances: 10 # Position 10 molecules at random",
            "instances: [ { position: [1, 2, 3], orientation: [4, 5, 6] } ]",
        ],
    )


class Molecules(BaseModel):
    """
    A model to describe the molecules to add to the sample

    """

    local: Optional[List[LocalMolecule]] = Field(
        None, description="The local molecules to include in the sample model"
    )

    pdb: Optional[List[PDBMolecule]] = Field(
        None, description="The PDB molecules to include in the sample model"
    )


class Ice(BaseModel):
    """
    A model to describe a uniform random atomic ice model. If generate is True
    then generate random water positions with a given density. It is usually
    better to use the Gaussian Random Field (GRF) ice model which can be set in
    the simulation model.

    """

    generate: bool = Field(
        False, description="Generate the atomic ice model (True/False)"
    )

    density: float = Field(940, description="The density of the ice (Kg/m3)")

    pack: bool = Field(
        False,
        description=(
            "Place the water molecules by hard-sphere packing, so no two "
            "overlap, instead of uniformly at random (True/False). Slower; a "
            "closer stand-in for real water's structure at short range"
        ),
    )


class SupportFilmMaterial(str, Enum):
    """
    An enumeration of support film materials

    """

    carbon = "carbon"
    gold = "gold"
    none = "none"


class SupportFilm(BaseModel):
    """
    A model to describe a support film (holey carbon/gold foil) with a circular hole

    """

    enabled: bool = Field(False, description="Enable support film simulation")
    material: SupportFilmMaterial = Field("carbon", description="Support film material")
    thickness: float = Field(
        120, description="Film thickness in Angstroms (12 nm typical for Quantifoil)"
    )
    hole_diameter: float = Field(
        12000, description="Hole diameter in Angstroms (1.2 um = 12000 A)"
    )
    density: Optional[float] = Field(
        None, description="Override density (g/cm^3). Auto-set from material if None."
    )


class Fiducial(BaseModel):
    """
    A model to describe gold fiducial nanoparticles for tilt-series alignment.

    Gold fiducials (typically 6-10 nm colloidal gold) are placed on or within
    the ice layer to provide high-contrast reference points for tilt-series
    alignment in IMOD, AreTomo, and WarpTools workflows.

    """

    diameter: float = Field(
        100,
        description="Fiducial diameter in Angstroms (e.g. 60 for 6 nm, 100 for 10 nm)",
        gt=0,
    )

    count: int = Field(
        10,
        description="Number of fiducial particles to place",
        gt=0,
    )

    placement: str = Field(
        "surface",
        description=(
            "Where to place fiducials: "
            "'surface' (top of ice), "
            "'both_surfaces' (top and bottom), "
            "'volume' (random in ice volume)"
        ),
    )

    occupancy: float = Field(
        1.0,
        description=(
            "Atom occupancy for gold atoms. Values > 1.0 boost scattering "
            "strength to compensate for GRF ice overlap (ice potential is "
            "added inside fiducial volume). Try 1.5-2.0 if fiducials appear "
            "too faint with implicit ice."
        ),
        gt=0,
    )


class Sputter(BaseModel):
    """
    A model to describe a sputter coating to the sample

    """

    element: str = Field(
        description="The symbol of the atom for the sputter coating material"
    )

    thickness: float = Field(description="The thickness of the sputter coating (A)")


class SampleMotion(BaseModel):
    """
    A model to describe sample motion using the viscek model

    """

    global_drift: Tuple[float, float] = Field(
        (0, 0), description="The global drift in x, y (A / fraction)"
    )

    interaction_range: float = Field(0, description="The interaction range (A)")

    velocity: float = Field(0, description="The particle velocity (A / fraction)")

    noise_magnitude: float = Field(
        0, description="The magnitude of the direction noise (degrees)"
    )


class SampleRegions(BaseModel):
    """
    Where a sample's regions come from: a file or the document itself

    """

    file: Optional[str] = Field(None, description="A parakeet-regions/1 JSON file")

    document: Optional[dict] = Field(
        None, description="A parakeet-regions/1 document given inline"
    )


class Sample(BaseModel):
    """
    A model to describe the sample

    """

    shape: Shape = Field(Shape(), description="The shape parameters of the sample")

    box: Tuple[float, float, float] = Field(
        (1000, 1000, 1000), description="The sample box (A, A, A)"
    )

    centre: Tuple[float, float, float] = Field(
        (500, 500, 500), description="The centre of rotation (A, A, A)"
    )

    coords: Optional[CoordinateFile] = Field(
        None, description="Coordinates to initialise the sample"
    )

    molecules: Optional[Molecules] = Field(
        None, description="The molecules to include in the sample model"
    )

    ice: Optional[Ice] = Field(None, description="The atomic ice model parameters.")

    sputter: Optional[Sputter] = Field(
        None, description="The sputter coating model parameters."
    )

    fiducials: Optional[Fiducial] = Field(
        None, description="Gold fiducial nanoparticle parameters."
    )

    support_film: Optional[SupportFilm] = Field(
        None, description="Support film (holey carbon/gold foil) parameters."
    )

    motion: Optional[SampleMotion] = Field(
        None, description="The sample motion parameters"
    )

    regions: Optional[SampleRegions] = Field(
        None,
        description=(
            "Regions of material (a parakeet-regions/1 document). With "
            "regions, the specimen's continuum is the regions and their "
            "medium instead of ice filling the shape; simulation.ice must be "
            "true"
        ),
    )


class Beam(BaseModel):
    """
    A model to describe the beam

    """

    energy: float = Field(300, description="The electron energy (keV)")

    energy_spread: float = Field(2.66e-6, description="The energy spread (dE/E)")

    acceleration_voltage_spread: float = Field(
        0.8e-6, description="The acceleration voltage spread (dV/V)"
    )

    electrons_per_angstrom: float = Field(
        140,
        description="The number of electrons per square angstrom. This is the dose per image (across all fractions).",
    )

    illumination_semiangle: float = Field(
        0.02, description="The illumination semiangle (mrad)."
    )

    theta: float = Field(0, description="The beam tilt theta angle (deg)")

    phi: float = Field(0, description="The beam tilt phi angle (deg)")

    incident_wave: Optional[str] = Field(
        None,
        description="The filename of a custom input wave function. The default is a flat field.",
    )


class Lens(BaseModel):
    """
    A model to describe the objective lens

    """

    c_10: float = Field(-20000, description="The defocus (A). Negative is underfocus.")
    c_12: float = Field(0, description="The 2-fold astigmatism (A)")
    phi_12: float = Field(
        0, description="The Azimuthal angle of 2-fold astigmatism (rad)"
    )

    c_21: float = Field(0, description="The Axial coma (A)")
    phi_21: float = Field(0, description="The Azimuthal angle of axial coma (rad)")
    c_23: float = Field(0, description="The 3-fold astigmatism (A)")
    phi_23: float = Field(
        0, description="The Azimuthal angle of 3-fold astigmatism (rad)"
    )

    c_30: float = Field(2.7, description="The 3rd order spherical aberration (mm)")
    c_32: float = Field(0, description="The Axial star aberration (A)")
    phi_32: float = Field(
        0, description="The Azimuthal angle of axial star aberration (rad)"
    )
    c_34: float = Field(0, description="The 4-fold astigmatism (A)")
    phi_34: float = Field(
        0, description="The Azimuthal angle of 4-fold astigmatism (rad)"
    )

    c_41: float = Field(0, description="The 4th order axial coma (A)")
    phi_41: float = Field(
        0, description="The Azimuthal angle of 4th order axial coma (rad)"
    )
    c_43: float = Field(0, description="The 3-lobe aberration (A)")
    phi_43: float = Field(
        0, description="The Azimuthal angle of 3-lobe aberration (rad)"
    )
    c_45: float = Field(0, description="The 5-fold astigmatism (A)")
    phi_45: float = Field(
        0, description="The Azimuthal angle of 5-fold astigmatism (rad)"
    )

    c_50: float = Field(0, description="The 5th order spherical aberration (A)")
    c_52: float = Field(0, description="The 5th order axial star aberration (A)")
    phi_52: float = Field(
        0, description="The Azimuthal angle of 5th order axial star aberration (rad)"
    )
    c_54: float = Field(0, description="The 5th order rosette aberration (A)")
    phi_54: float = Field(
        0, description="The Azimuthal angle of 5th order rosette aberration (rad)"
    )
    c_56: float = Field(0, description="The 6-fold astigmatism (A)")
    phi_56: float = Field(
        0, description="The Azimuthal angle of 6-fold astigmatism (rad)"
    )

    inner_aper_ang: float = Field(0, description="The inner aperture angle")
    outer_aper_ang: float = Field(0, description="The outer aperture angle")

    c_c: float = Field(2.7, description="The chromatic aberration (mm)")

    current_spread: float = Field(0.33e-6, description="The current spread (dI/I)")

    defocus_spread_sigma: Optional[float] = Field(
        None,
        ge=0,
        description=(
            "The total defocus spread (A, standard deviation), taken as given "
            "in place of the one derived from c_c, the energy spread and the "
            "voltage and current stabilities; for an instrument whose "
            "temporal envelope is known but not its parts. None (the default) "
            "derives it. Not yet defined for the energy-binned inelastic "
            "models (unfiltered, mp_loss, cc_corrected), which refuse it"
        ),
    )


class Detector(BaseModel):
    """
    A model to describe the detector

    """

    nx: int = Field(1000, description="The number of pixels in X")

    ny: int = Field(1000, description="The number of pixels in Y")

    pixel_size: float = Field(1, description="The pixel size (A)")

    dqe: bool = Field(False, description="Use the DQE model (True/False)")

    mtf: Optional[str] = Field(
        None,
        description=(
            "The detector MTF: the name of a built-in preset "
            "(parakeet.mtf.presets_available()) or the path to a RELION MTF "
            "star file. None for an ideal detector."
        ),
    )

    mtf_pixel_size: Optional[float] = Field(
        None,
        description=(
            "The pixel size (A) the MTF curve is tabulated against, if it "
            "differs from pixel_size. An MTF is in cycles per pixel, so the "
            "curve only means something alongside the pixel it was measured "
            "on; this is RELION's --mtf_angpix. None means the curve is "
            "tabulated against this detector's own pixel: the image's pixel, "
            "which is pixel_size x simulation.output_binning."
        ),
    )

    origin: Tuple[int, int] = Field(
        (0, 0), description="The origin of the detector in lab space(A,A)"
    )


class MicroscopeModel(str, Enum):
    """
    An enumeration to describe the microscope model

    """

    krios = "krios"
    talos = "talos"


class PhasePlate(BaseModel):
    """
    A model to describe the phase plate

    """

    use: bool = Field(False, description="Use the phase plate")

    phase_shift: float = Field(90, description="The phase shift (degrees)")

    radius: float = Field(0.005, gt=0, description="The spot radius (1/A)")


class Microscope(BaseModel):
    """
    A model to describe the microscope

    """

    model: Optional[MicroscopeModel] = Field(
        None, description="Use parameters for a given microscope model"
    )

    beam: Beam = Field(Beam(), description="The beam model parameters")

    lens: Lens = Field(Lens(), description="The lens model parameters")

    phase_plate: PhasePlate = Field(
        PhasePlate(), description="The phase plate parameters"
    )

    objective_aperture_cutoff_freq: Optional[float] = Field(
        None, description="The objective aperture cutoff frequency (1/A)"
    )

    detector: Detector = Field(Detector(), description="The detector model parameters")


class ScanMode(str, Enum):
    """
    An enumeration to describe the scan mode

    """

    manual = "manual"
    still = "still"
    tilt_series = "tilt_series"
    dose_symmetric = "dose_symmetric"
    single_particle = "single_particle"
    helical_scan = "helical_scan"
    nhelix = "nhelix"
    beam_tilt = "beam_tilt"
    grid_scan = "grid_scan"


class Drift(BaseModel):
    """
    A model to describe the beam drift

    """

    x: Union[float, Tuple[float, float]] = Field(
        0, description="The model for the x drift a + b*theta**4 (A)"
    )
    y: Union[float, Tuple[float, float]] = Field(
        0, description="The model for the y drift a + b*theta**4 (A)"
    )
    z: Union[float, Tuple[float, float]] = Field(
        0, description="The model for the z drift a + b*theta**4 (A)"
    )


class Scan(BaseModel):
    """
    A model to describe the scan

    """

    mode: ScanMode = Field("still", description="Set the scan mode")

    axis: Tuple[float, float, float] = Field(
        (0, 1, 0), description="The scan axis vector"
    )

    start_angle: float = Field(0, description="The start angle for the rotation (deg)")

    step_angle: float = Field(0, description="The step angle for the rotation (deg)")

    start_pos: Union[float, Tuple[float, float]] = Field(
        0, description="The start position for a translational scan (A)"
    )

    step_pos: Union[float, Tuple[float, float], Auto] = Field(
        "auto", description="The step distance for a translational scan (A)"
    )

    num_images: Union[int, Tuple[int, int]] = Field(
        1,
        description=(
            "The number of images to simulate. "
            "For a tilt series this is the number of tilt steps. "
            "If num_fractions is also set to something other than 1, "
            "then there will be num_fractions number of 'movie frames' per 'image'"
        ),
    )

    num_fractions: int = Field(
        1,
        description=(
            "The number of movie frames. This refers to the frames of the micrograph 'movies'. "
            "For a tilt series, all these images will be at the same step and the dose for a 'single image' "
            "will be fractionated over these image frames"
        ),
    )

    num_nhelix: int = Field(1, description="The number of scans in an n-helix")

    exposure_time: float = Field(1, description="The exposure time per image (s)")

    angles: Optional[List[float]] = Field(
        None,
        description=(
            "The list of angles to use (deg). This field is used when the mode"
            "is set to 'manual' or 'beam tilt'."
        ),
    )

    positions: Optional[Union[List[float], List[Tuple[float, float]]]] = Field(
        None,
        description=(
            "The list of positions to use (A). This field is used when the mode"
            "is set to 'manual' or 'beam tilt'. Each element in the list can "
            "either be a single value in which case the position is specified "
            "along the rotation axis, or can be two values in which case the "
            "position is specified in X and Y."
        ),
    )

    defocus_offset: Optional[List[float]] = Field(
        None,
        description=(
            "The list of defoci to use (A). This field is used when the mode"
            "is set to 'manual' or 'single_particle'"
        ),
    )

    theta: Optional[Union[float, List[float]]] = Field(
        None,
        description=(
            "The list of theta angles to use (mrad) for the beam tilt."
            "This must either be the same length as phi or a scalar"
        ),
    )

    phi: Optional[Union[float, List[float]]] = Field(
        None,
        description=(
            "The list of phi angles to use (mrad) for the beam tilt."
            "This must either be the same length as theta or a scalar"
        ),
    )

    drift: Optional[Drift] = Field(None, description="The drift model parameters")

    dose_per_image: Optional[List[float]] = Field(
        None,
        description=(
            "The dose of each image (electrons per A^2, across all its "
            "fractions), one per image in image number order, which is the "
            "order the images are taken (for dose_symmetric, sorted by "
            "|angle|). Overrides microscope.beam.electrons_per_angstrom. "
            "The radiation damage model then uses the cumulative dose"
        ),
    )


class InelasticModel(str, Enum):
    """
    A model to describe the inelastic scattering mode

    """

    zero_loss = "zero_loss"
    mp_loss = "mp_loss"
    unfiltered = "unfiltered"
    cc_corrected = "cc_corrected"


class MPLPosition(str, Enum):
    """
    A model to describe the MPL position mode

    """

    peak = "peak"
    optimal = "optimal"


class SpectrumTable(BaseModel):
    """
    A tabulated power spectrum for the GRF ice model, in place of its two
    Gaussians: P(q) at knots q (1/A), interpolated linearly, held at the first
    knot's value below it and zero above the last. The scale of P does not
    matter (the variance comes from variance_constant). Given as q and P, or
    as a JSON file holding "q" and "P".

    """

    q: Optional[List[float]] = Field(None, description="The knots (1/A)")

    P: Optional[List[float]] = Field(None, description="The power at the knots")

    file: Optional[str] = Field(
        None, description='A JSON file with "q" and "P" (read when loaded)'
    )

    @model_validator(mode="after")
    def _load_and_check(self):
        if self.file is not None:
            if self.q is not None or self.P is not None:
                raise ValueError("spectrum_table: give q and P, or file, not both")
            import json

            with open(self.file) as f:
                table = json.load(f)
            self.q = [float(v) for v in table["q"]]
            self.P = [float(v) for v in table["P"]]
        if self.q is None or self.P is None:
            raise ValueError("spectrum_table needs q and P, or a file")
        if len(self.q) != len(self.P) or len(self.q) < 2:
            raise ValueError("spectrum_table needs at least 2 knots and as many P as q")
        import math

        if not all(math.isfinite(v) for v in self.q + self.P):
            raise ValueError("spectrum_table values must be finite")
        if self.q[0] <= 0 or any(b <= a for a, b in zip(self.q, self.q[1:])):
            raise ValueError("spectrum_table q must start above 0 and increase")
        if any(v < 0 for v in self.P):
            raise ValueError("spectrum_table P must not be negative")
        return self


# The engine's variance per molecule of water (python-multem, when v0 is unset)
WATER_VARIANCE_CONSTANT = 10195.82

# A vitreous ring's peak over the broad term's, from the X-ray structure factor
# of low-density amorphous ice
RING_PEAK_OVER_BROAD = 8.9


def _ring_moment(m, s):
    """int_0^inf q exp(-(q - m)^2 / (2 s^2)) dq, the 2-D weight of a ring"""
    return s * s * math.exp(-0.5 * m * m / (s * s)) + m * s * math.sqrt(
        0.5 * math.pi
    ) * (1 + math.erf(m / (s * math.sqrt(2.0))))


class IceParameters(BaseModel):
    """
    A model to describe the ice parameters

    """

    m1: float = Field(0, description="The mean of gaussian 1")
    m2: float = Field(
        1.0 / 2.88,
        description=(
            "The mean of gaussian 2 (1/A), the ice's structure peak. The default, "
            "1/2.88, is the peak of the room-temperature water the model was "
            "fitted to; plunge-frozen vitreous ice has its first ring near "
            "3.7 A (3.67 A by X-rays, 3.73-3.77 A by electrons). ring: vitreous "
            "sets the ring measured in images"
        ),
    )
    s1: float = Field(0.731, description="The standard deviation of gaussian 1")
    s2: float = Field(0.081, description="The standard deviation of gaussian 2")
    a1: float = Field(0.199, description="The amplitude of gaussian 1")
    a2: float = Field(0.801, description="The amplitude of gaussian 2")
    density: float = Field(0.94, gt=0, description="The density of the ice (g/cm^3)")

    spectrum_table: Optional[SpectrumTable] = Field(
        None,
        description=(
            "A tabulated power spectrum replacing the two Gaussians (needs the "
            "engine's spectrum_table). Set variance_constant to the table's "
            "own variance per molecule with it"
        ),
    )

    mean_constant: Optional[float] = Field(
        None,
        gt=0,
        description=(
            "The engine's mean potential per molecule (V A^3), replacing "
            "water's; None keeps water's"
        ),
    )

    inelastic_mfp_A: Optional[float] = Field(
        None,
        gt=0,
        description=(
            "The inelastic mean free path (A) of this material at the beam "
            "energy, for the zero-loss filter over a sample with regions; None "
            "is water's (parakeet.inelastic.MEAN_FREE_PATH)"
        ),
    )

    variance_constant: Optional[float] = Field(
        None,
        gt=0,
        description=(
            "The engine's potential variance per molecule, replacing water's; "
            "None keeps water's"
        ),
    )

    preset: Optional[Literal["vitreous_ice_md", "liquid_water_md"]] = Field(
        None,
        description=(
            "A tabulated spectrum shipped with Parakeet (parakeet/data/ice_spectra, "
            "see PROVENANCE.md there): vitreous_ice_md or liquid_water_md. It sets "
            "spectrum_table, and variance_constant unless one is given. None (the "
            "default) keeps the two Gaussians"
        ),
    )

    ring: Optional[Literal["vitreous"]] = Field(
        None,
        description=(
            "vitreous sets the structure peak to plunge-frozen ice's as seen in "
            "images: m2 = 1/3.6 and s2 = 0.027 (1/A), fitted to the circular "
            "averages of McMullan, Vinothkumar & Henderson 2015, Ultramicroscopy "
            "158:26, Fig. 4. Its peak is 8.9 times the broad term's, a2 = 8.9 "
            "a1, from the X-ray structure factor of low-density amorphous ice "
            "(Mariedahl et al. 2018, J Phys Chem B 122:7616). The variance per "
            "molecule is set with it, in proportion to the spectrum's total, so "
            "the broad term (the flat level) stays where the default has it. "
            "An m2, s2, a2 or variance_constant given with it must agree. None "
            "(the default) keeps them as given"
        ),
    )

    @model_validator(mode="after")
    def _apply_ring(self):
        if self.ring is None:
            return self
        if self.preset is not None or self.spectrum_table is not None:
            raise ValueError(
                "ice parameters: a ring shapes the two Gaussians, which a "
                "tabulated spectrum replaces; give one or the other"
            )
        m2, s2 = 1.0 / 3.6, 0.027
        a2 = RING_PEAK_OVER_BROAD * self.a1
        # The engine fixes each slice's variance at the variance per molecule,
        # shared between the terms by their 2-D weights (a times the moment of
        # its Gaussian); scale it with the total so the broad term keeps its
        # level
        default = IceParameters.model_fields

        def total(a1, m1, s1, a2, m2, s2):
            return a1 * _ring_moment(m1, s1) + a2 * _ring_moment(m2, s2)

        before = total(
            *(default[k].default for k in ("a1", "m1", "s1", "a2", "m2", "s2"))
        )
        after = total(self.a1, self.m1, self.s1, a2, m2, s2)
        ring = {
            "m2": m2,
            "s2": s2,
            "a2": a2,
            "variance_constant": WATER_VARIANCE_CONSTANT * after / before,
        }
        for name, value in ring.items():
            given = getattr(self, name)
            if (
                name in self.model_fields_set
                and given is not None
                and abs(given - value) > 1e-9 * abs(value)
            ):
                raise ValueError(
                    f"ice parameters: ring {self.ring} sets {name} = {value:.6g}, "
                    f"not {given:.6g}"
                )
            setattr(self, name, value)
        return self

    @model_validator(mode="after")
    def _apply_preset(self):
        if self.preset is None:
            return self
        import json

        from parakeet.data import ice_spectrum_path

        with open(ice_spectrum_path(self.preset)) as f:
            table = json.load(f)
        q, P = [float(v) for v in table["q"]], [float(v) for v in table["P"]]
        # A config written out after loading carries the preset's own table:
        # that is the same thing said twice, not a second spectrum
        given = self.spectrum_table
        if given is not None and (given.q != q or given.P != P):
            raise ValueError(
                "ice parameters: give a preset or a spectrum_table, not both"
            )
        self.spectrum_table = SpectrumTable(q=q, P=P)
        if self.variance_constant is None:
            self.variance_constant = float(table["V0"])
        return self


class SqRatioAxis(BaseModel):
    """One axis of an MD/IAM ratio table: R at knots q (1/A)"""

    q: List[float] = Field(..., description="The knots (1/A, q = 1/d)")
    R: List[float] = Field(..., description="MD/IAM at the knots")


class SqRatio(BaseModel):
    """
    A material's MD/IAM ratio table for simulation.elastic_out
    (parakeet.elastic.RatioTable): R(q) multiplies the independent-atom
    dsigma/dq of the scattering the grid cannot hold. Given inline or as a
    JSON file with the same fields; a field set in both must agree. The
    convention fields are required, so a table in another convention is
    refused rather than read wrongly

    """

    entries: Optional[Literal["projection"]] = Field(
        None,
        description=(
            "What an axis entry is: projection, the 2D spectrum of slabs whose "
            "normal is the axis (the beam), binned over q perpendicular to it. "
            "Required"
        ),
    )

    q_units: Optional[Literal["inv_angstrom"]] = Field(
        None,
        description="The q convention: inv_angstrom, q = 1/d (no 2 pi). Required",
    )

    orientation: Optional[Literal["isotropic", "region_normal"]] = Field(
        None,
        description=(
            "isotropic: R_eff is the equal three-axis mean (s = 2/3); "
            "region_normal: s = <sin^2 theta_n> per image, over the material's "
            "volume in the image columns, from the region normals "
            "(parakeet.sample._regions.orientation_weight); needs normal_axis z. "
            "Required"
        ),
    )

    normal_axis: Optional[Literal["x", "y", "z"]] = Field(
        None,
        description=(
            "The axis of the source box along the membrane normal. Required for "
            "orientation region_normal, and it must be z there (permute the "
            "axes when exporting the table)"
        ),
    )

    file: Optional[str] = Field(None, description="A JSON file with these fields")

    file_sha256: Optional[str] = Field(
        None, description="Set when the file is read (provenance)"
    )

    axes: Optional[Dict[Literal["x", "y", "z"], SqRatioAxis]] = Field(
        None, description="R(q) per axis; x, y in a membrane's plane, z its normal"
    )

    dz_eff_A: Optional[Dict[Literal["x", "y", "z"], float]] = Field(
        None, description="The slab thickness each axis's entry came from (A)"
    )

    phase: Optional[Literal["glass", "liquid"]] = Field(
        None, description="The MD phase"
    )

    uncertainty: Optional[Dict[str, Any]] = Field(
        None, description="e.g. the x-vs-y spread and the dz-pair spread"
    )

    source: Optional[Dict[str, Any]] = Field(
        None,
        description="Where the table came from (directory, script, sha256, replica)",
    )

    @model_validator(mode="after")
    def _load_and_check(self):
        if self.file is not None:
            import hashlib
            import json

            raw = open(self.file, "rb").read()
            sha = hashlib.sha256(raw).hexdigest()
            if self.file_sha256 is not None and self.file_sha256 != sha:
                raise ValueError(
                    "sq_ratio: %s has sha256 %s, not the %s given"
                    % (self.file, sha, self.file_sha256)
                )
            self.file_sha256 = sha
            table = json.loads(raw)
            for key in (
                "entries",
                "q_units",
                "orientation",
                "normal_axis",
                "axes",
                "dz_eff_A",
                "phase",
                "uncertainty",
                "source",
            ):
                if key not in table:
                    continue
                value = table[key]
                if key == "axes":
                    value = {a: SqRatioAxis(**v) for a, v in value.items()}
                mine = getattr(self, key)
                if mine is None:
                    setattr(self, key, value)
                elif mine != value:
                    raise ValueError(
                        "sq_ratio: %s differs between the setting and %s"
                        % (key, self.file)
                    )
        for key in ("entries", "q_units", "orientation", "axes", "dz_eff_A"):
            if getattr(self, key) is None:
                raise ValueError("sq_ratio: %s is required" % key)
        missing = [
            a for a in ("x", "y", "z") if a not in self.axes or a not in self.dz_eff_A
        ]
        if missing:
            raise ValueError(
                "sq_ratio: axes and dz_eff_A need x, y and z (missing %s)" % missing
            )
        if self.orientation == "region_normal" and self.normal_axis != "z":
            raise ValueError(
                "sq_ratio: orientation region_normal needs normal_axis z (the membrane "
                "normal along the table's z axis; got %r)" % self.normal_axis
            )
        import parakeet.elastic

        # the same checks the engine makes, at load time
        parakeet.elastic.ratio_table(self.model_dump())
        return self


class Material(IceParameters):
    """
    A material of the specimen's continuum, for sample.regions

    The fields are the GRF ice model's (IceParameters), applied to another
    material: the spectrum (m1, m2, s1, s2, a1, a2, or a spectrum_table) and a
    density that the engine turns into a number of water molecules per unit
    volume. The engine's mean and variance per molecule are water's unless
    mean_constant and variance_constant are given, so a material that is not
    water needs those constants, in the engine's units per water-equivalent
    molecule.

    """

    representation: Literal["grf"] = Field(
        "grf",
        description=(
            "How the material is represented: grf, a Gaussian random field "
            "drawn per slice (the only one so far)"
        ),
    )

    number_density_A3: Optional[Dict[str, float]] = Field(
        None,
        description=(
            "The material's physical composition: element symbol -> atoms per "
            "A^3, hydrogens included. Used by simulation.elastic_out for the "
            "scattering the grid cannot hold; a material without it gets no "
            "such term (the render says so). Not the engine's density, which "
            "counts water-equivalent molecules"
        ),
    )

    sq_ratio: Optional[SqRatio] = Field(
        None,
        description=(
            "An MD/IAM ratio table for simulation.elastic_out (SqRatio); None "
            "(the default) for independent atoms. Needs number_density_A3"
        ),
    )

    @model_validator(mode="after")
    def _check_number_density(self):
        if self.sq_ratio is not None and self.number_density_A3 is None:
            raise ValueError("sq_ratio needs number_density_A3 (the IAM it multiplies)")
        if self.number_density_A3 is None:
            return self
        import parakeet.elastic

        for element, n in self.number_density_A3.items():
            if element not in parakeet.elastic.ATOMIC_NUMBER:
                raise ValueError(
                    "number_density_A3: unknown element %r (known: %s)"
                    % (element, ", ".join(parakeet.elastic.ATOMIC_NUMBER))
                )
            if not (n >= 0 and n < float("inf")):
                raise ValueError(
                    "number_density_A3[%s] must be finite and >= 0" % element
                )
        return self


class ElasticOut(BaseModel):
    """
    The elastic scattering a band-limited multislice grid cannot hold
    (parakeet.elastic): an amplitude loss on the exit wave from each pixel's
    path through each material

    """

    model: Literal["iam", "lenz"] = Field(
        "iam",
        description=(
            "The cross-section: iam, independent atoms with the International "
            "Tables Vol. C Table 4.3.2.2 scattering factors; lenz, the screened "
            "Rutherford form (an analytic check)"
        ),
    )

    halo: bool = Field(
        False,
        description=(
            "The scattering the aperture would pass but the grid cannot hold: "
            "True puts it back as intensity, displaced over rings of radius "
            "lambda q |c_10 + C_s lambda^2 q^2| about the pixel it left (one "
            "defocus per image; electrons whose rings leave the field are lost "
            "there); False removes it as if lost, an upper bound on the loss"
        ),
    )

    halo_grid: Literal["field", "canvas"] = Field(
        "field",
        description=(
            "The halo's coarse grid. 'field': its lattice starts at the detector "
            "field's first pixel and its pixel is sized from the field, and the "
            "interpolated halo is not rescaled, so the margin changes nothing in "
            "the field once it covers the halo's reach (recorded as reach_px). "
            "'canvas': the lattice starts at the canvas corner and the halo is "
            "rescaled over the whole canvas, as renders before it (reproduces "
            "them)"
        ),
    )


class Simulation(BaseModel):
    """
    A model to describe the simulation parameters

    """

    slice_thickness: float = Field(3.0, description="The multislice thickness (A)")

    margin: int = Field(100, description="The margin around the image")

    padding: int = Field(100, description="Additional padding")

    precision: Literal["float", "double"] = Field(
        "float",
        description=(
            "The multislice engine's floating-point precision. 'float' (the "
            "default, as before) accumulates round-off over many slices: for "
            "thousands of slices the exit wave's norm can drift by ~1e-3 "
            "depending on the grid. 'double' removes that drift at about "
            "1.3-2.2x the exit wave's run time"
        ),
    )

    division_thickness: int = Field(100, description="Deprecated")

    ice: bool = Field(
        False, description="Use the Gaussian Random Field ice model (True/False)"
    )

    ice_parameters: IceParameters = Field(
        IceParameters(), description="The parameters for the GRF ice model"
    )

    seed: Optional[int] = Field(
        None,
        ge=0,
        description=(
            "The base seed of the simulation's random parts: the GRF ice (one "
            "field per image, shared by its fractions) and the detector noise "
            "(per frame). None draws a fresh one per run, recorded in the "
            "output metadata (seed, noise_seed) and the log"
        ),
    )

    allow_uncalibrated_sampling: bool = Field(
        False,
        description=(
            "Run the GRF ice model at a pixel area above 4 A^2 with the "
            "band-limited potential off, where its corrections clamp (warns "
            "instead of raising)"
        ),
    )

    materials: Optional[Dict[str, Material]] = Field(
        None,
        description=(
            "The materials sample.regions may name, by name. 'water' is the "
            "ice (ice_parameters) unless defined here; 'vacuum' is always "
            "available"
        ),
    )

    inelastic_map_stride: int = Field(
        8,
        ge=1,
        description=(
            "For a sample with regions and the zero_loss model: the pixels "
            "between the rays traced for the per-pixel path through each "
            "material (interpolated between them)"
        ),
    )

    grf_draw: Literal["keyed", "shared"] = Field(
        "keyed",
        description=(
            "For a sample with regions, how the GRF texture is drawn. 'keyed': each "
            "region's field is a function of the seed, the region's id and the "
            "slice's index on a lattice anchored at the sample centre, so regions "
            "the image cannot see are dropped without changing the others (needs "
            "an engine with the keyed field and a seed; otherwise 'shared' is "
            "used and the render says so). 'shared': the engine's one sequential "
            "field, as renders before the keyed field (reproduces them)"
        ),
    )

    region_composition: Literal["interval", "legacy"] = Field(
        "interval",
        description=(
            "For a sample with regions and partial_volume_samples > 0, how a "
            "region's slice fraction takes off the regions that outrank it. "
            "'interval': the region's part of each pixel's column through the "
            "slice less the union of theirs, exact wherever they lie inside it, "
            "abut it or nest in each other (needs an engine with it; otherwise "
            "'legacy' is used and the render says so). 'legacy': its fraction "
            "less each one's whole fraction, which takes material from a region "
            "where an outranking region only abuts it, or where two nest; as "
            "renders before the interval composition (reproduces them)"
        ),
    )

    orientation_weight_stride: int = Field(
        8,
        ge=1,
        description=(
            "For a material whose sq_ratio has orientation region_normal: the "
            "pixels between the rays that sample its volume in the image columns "
            "for the orientation weight s"
        ),
    )

    inelastic_map_workers: int = Field(
        1,
        ge=1,
        description=(
            "For a sample with regions: the processes tracing the exact "
            "per-pixel paths (elastic_out); the maps do not depend on it"
        ),
    )

    solvent_displacement: Literal["volume", "legacy"] = Field(
        "volume",
        description=(
            "How molecules displace the GRF medium. volume (the default): each "
            "atom displaces its own volume (from its residue's partial specific "
            "volume), so the medium is fully displaced inside molecules and kept "
            "outside them. legacy: the engine's original rule (a third of the "
            "medium kept wherever the atomic potential is positive), kept for "
            "regression comparison only; it makes molecules' contrast depend on "
            "the pixel size"
        ),
    )

    solvent_volume_sigma_A: Optional[float] = Field(
        None,
        gt=0,
        description="The width (A) over which an atom's displaced volume is spread; None for the default",
    )

    partial_volume_samples: int = Field(
        0,
        ge=0,
        description=(
            "How the GRF ice and regions of material fill each multislice slice. "
            "0 (the default): a pixel's slice takes a region wholly or not at "
            "all, by the slice's midpoint, so a face parallel to the slices "
            "puts a path off by up to a slice thickness. n > 0: the fraction of "
            "the slice inside, from n sub-slice tests (error at most dz/(2n) per "
            "face); needs the engine's partial_volume"
        ),
    )

    output_binning: int = Field(
        1,
        ge=1,
        description=(
            "Bin the image by this factor before it is detected: blocks of "
            "b x b pixels of the noiseless intensity are averaged, and the "
            "shot noise, MTF and DQE are those of the bigger pixel. The "
            "exit wave and optics stay at detector.pixel_size; the image "
            "file's pixel is pixel_size x output_binning. detector.nx and "
            "detector.ny must be multiples of it"
        ),
    )

    radiation_damage_model: bool = Field(
        False, description="Use the radiation damage model (True/False)"
    )

    formal_charges: Literal["neutral", "ions"] = Field(
        "neutral",
        description=(
            "What the engine is told about the formal charges a structure "
            "carries (e.g. pdbx_formal_charge on protonated residues). "
            "'neutral' (default): every atom is passed as the neutral atom. "
            "'ions': charges are passed, and MULTEM renders an ion as Peng et "
            "al.'s parameterisation plus its net charge as a Coulomb term "
            "screened over 2 A, which describes an isolated ion rather than a "
            "charged group in solvent; a charge MULTEM has no parameters for "
            "(e.g. N+1, H+1) is rendered as the neutral atom, so a structure's "
            "cations and anions are not treated alike"
        ),
    )

    inelastic_model: Optional[InelasticModel] = Field(
        None, description="The inelastic model parameters"
    )

    molecule_inelastic_mfp_A: Optional[float] = Field(
        None,
        gt=0,
        description=(
            "The inelastic mean free path (A) of the sample's molecules. Set, "
            "the exit wave records each frame's projected molecule volume "
            "(atoms' displaced volumes per pixel), and the zero_loss and "
            "plasmon unfiltered models add the molecules' own inelastic path "
            "and take off the ice they displace: tau += path * (1/this - "
            "1/the ice's). None (the default) leaves molecules out of the "
            "inelastic optical depth. Every atom of the sample counts as a "
            "molecule, so it is not for samples with explicit (atomic) ice"
        ),
    )

    molecule_elastic_out: bool = Field(
        False,
        description=(
            "With elastic_out: the molecules' own elastic scattering the grid "
            "cannot hold, lost outside the aperture (and with the halo, the "
            "band returned), less that of the ice they displace. The exit wave "
            "records each element's areal density and the molecules' projected "
            "volume; without it elastic_out treats a molecule as the ice it "
            "displaces, so a molecule loses nothing outside the aperture of its "
            "own"
        ),
    )

    envelope_background: Optional[Literal["uniform", "local"]] = Field(
        None,
        description=(
            "Give back the intensity the coherence envelopes take from the "
            "wave, so each image keeps the electrons the aperture passes. The "
            "envelopes E multiply the wave's spectrum, which removes intensity, "
            "whereas the average over defocus and illumination angle they "
            "approximate conserves it. uniform: a constant, sum |psi(q)|^2 "
            "(|C0|^2 - |C|^2) / N^2 per image (C the CTF, C0 the CTF with no "
            "envelopes), exact in the mean. local: a second image, "
            "|IFFT(psi(q) C0 sqrt(1 - E^2))|^2, with the same mean but returned "
            "where the scattering came from, so a molecule's own share stays "
            "near it (one more FFT per image and energy bin; it keeps some fine "
            "speckle between scattered waves the true average washes out). "
            "None (the default) keeps the envelope-only image"
        ),
    )

    molecule_inelastic_ratio: Optional[Dict[Literal["protein", "nucleic"], float]] = (
        Field(
            None,
            description=(
                "The molecules' inelastic mean free paths as ratios to the ice's, "
                "per residue class: {protein: r_p, nucleic: r_n}, both given. Each "
                "atom's class is read from its displaced volume (Parakeet's "
                "VOLUME_CLASSES; other residues count as protein), the exit wave "
                "records one projected path per class, and the zero_loss and "
                "plasmon unfiltered models add path_c * (1/(r_c * ice mfp) - "
                "1/ice mfp). Not with molecule_inelastic_mfp_A"
            ),
        )
    )

    @field_validator("molecule_inelastic_ratio")
    @classmethod
    def _ratio_both(cls, v):
        if v is not None:
            if set(v) != {"protein", "nucleic"}:
                raise ValueError("molecule_inelastic_ratio needs protein and nucleic")
            if any(not (x > 0) for x in v.values()):
                raise ValueError("molecule_inelastic_ratio values must be > 0")
        return v

    @model_validator(mode="after")
    def _one_molecule_rule(self):
        if self.molecule_inelastic_ratio is not None and self.molecule_inelastic_mfp_A:
            raise ValueError(
                "give molecule_inelastic_mfp_A or molecule_inelastic_ratio, not both"
            )
        return self

    unfiltered_spectrum: Optional[Literal["landau", "plasmon"]] = Field(
        None,
        description=(
            "The energy-loss spectrum of the unfiltered model. None or landau "
            "(the default): a Landau distribution over the sample shape's "
            "thickness. plasmon: Poisson multiples of the plasmon over each "
            "pixel's optical depth (the regions' materials, or the shape's "
            "thickness over the ice's inelastic mean free path), the zero-loss "
            "filter's spectrum, in bins n = 0..3 and a remainder; each bin's "
            "weight goes on the exit wave's amplitude before it is imaged at "
            "its own energy and defocus"
        ),
    )

    mp_loss_width: Optional[float] = Field(
        None,
        description=(
            "The energy filter slit width (eV). Used by the mp_loss model to "
            "place the slit on the plasmon peak, and by the zero_loss model to "
            "decide how many plasmon replicas the slit admits. A slit narrower "
            "than twice the plasmon energy passes the zero-loss peak only."
        ),
    )

    mp_loss_position: MPLPosition = Field(
        "peak", description="The MPL energy filter position"
    )

    elastic_out: Optional[ElasticOut] = Field(
        None,
        description=(
            "Remove the elastic scattering the grid cannot hold, per material "
            "(parakeet.elastic; needs sample.regions and the band-limited "
            "potential). None (the default) leaves the exit wave as it is"
        ),
    )

    sensitivity_coefficient: float = Field(
        0.022,
        description=(
            "The radiation damage model sensitivity coefficient. "
            "This value relates the value of an isotropic B factor to the number of "
            "incident electrons. Typical values for this (calibrated from X-ray and EM data) "
            "range between 0.02 and 0.08 where a higher value will result in a larger B factor."
        ),
    )


class Device(str, Enum):
    """
    An enumeration to set whether to run on the GPU or CPU

    """

    gpu = "gpu"
    cpu = "cpu"


class Multiprocessing(BaseModel):
    """
    The multiprocessing parameters

    """

    device: Device = Field("gpu", description="The device to use (cpu or gpu)")

    nproc: int = Field(1, description="The number of processes", gt=0)

    gpu_id: List[int] = Field([0], description="The GPU id for each thread")


class OutputDType(str, Enum):
    """
    Supported output data types for MRC/HDF5 image files

    """

    float16 = "float16"
    float32 = "float32"
    int16 = "int16"
    uint16 = "uint16"


class Output(BaseModel):
    """
    Output format parameters

    """

    dtype: OutputDType = Field(
        "float16",
        description=(
            "Output data type for image and optics files. "
            "float16 (default) halves file size vs float32. "
            "int16/uint16 apply linear rescaling to integer range."
        ),
    )

    intensity_range: Optional[Tuple[float, float]] = Field(
        None,
        description=(
            "The (min, max) intensity mapped onto the integer range when dtype "
            "is int16/uint16. Required for multi-frame output: frames are "
            "written one at a time, so without a fixed range each frame would "
            "be rescaled independently and intensities could not be compared "
            "between tilts. Ignored for float dtypes."
        ),
    )


class Config(BaseModel):
    """
    The Parakeet configuration parameters

    """

    sample: Sample = Field(
        Sample(),
        description="The sample parameters",
    )

    microscope: Microscope = Field(
        Microscope(),
        description="The microscope parameters",
    )

    scan: Scan = Field(Scan(), description="The scan parameters")

    simulation: Simulation = Field(
        Simulation(), description="The simulation parameters"
    )

    multiprocessing: Multiprocessing = Field(
        Multiprocessing(), description="The multiprocessing parameters"
    )

    output: Output = Field(Output(), description="The output format parameters")


def default() -> Config:
    """
    Return:
        obj: the default configuration

    """
    return Config()


def save(config: Config, filename: str = "config.yaml", **kwargs):
    """
    Save the configuration file

    Args:
        config (str): The configuration object
        filename (str): The configuration filename

    """

    # Get the dictionary
    d = config.model_dump(**kwargs)

    # Write the output file
    with open(filename, "w") as outfile:
        yaml.safe_dump(d, outfile)


def load(config: Union[str, dict] = None) -> Config:
    """
    Load the configuration from the various inputs

    Args:
        config (str): The config filename or config dictionary

    Returns:
        dict: The configuration dictionary

    """

    # If the yaml configuration is set then merge the configuration
    if config:
        if isinstance(config, str):
            with open(config) as infile:
                config_file = yaml.safe_load(infile)
        else:
            config_file = config
    else:
        config_file = {}

    # Get the configuration
    return Config(**config_file)


def new(filename: str = "config.yaml", full: bool = False) -> Config:
    """
    Generate a new config file

    Args:
        filename: The config filename
        full: Full or basic configuration

    """

    # Get the configuration object
    config = Config()

    # Set items to include in output
    if full:
        include = None
    else:
        include = {
            "microscope": {
                "beam": {
                    "electrons_per_angstrom",
                    "energy",
                    "illumination_semiangle",
                },
                "detector": {
                    "nx",
                    "ny",
                    "pixel_size",
                },
                "lens": {
                    "c_10",
                    "c_30",
                    "c_c",
                },
            },
            "sample": {
                "box",
                "centre",
                "molecules",
                "shape",
            },
            "scan": {
                "mode",
                "num_images",
                "start_angle",
                "step_angle",
            },
            "simulation": {"ice"},
        }

    # Save the config file
    save(config, filename, include=include)

    # Return the config
    return config


def edit(
    in_filename: str = "config.yaml", out_filename: str = None, config_obj: str = ""
):
    """
    Edit the configuration

    """

    def get_config_obj(config_obj):
        if isinstance(config_obj, str):
            return yaml.safe_load(config_obj)
        return config_obj

    # Check the output filename
    if out_filename is None:
        out_filename = in_filename

    # Parse the arguments
    config = load(in_filename)

    # Merge the dictionaries
    d1 = config.model_dump(exclude_unset=True)
    d2 = get_config_obj(config_obj)
    d = deepmerge(d1, d2)

    # # Load the new configuration
    config = load(d)

    # Save the config
    save(config, out_filename, exclude_unset=True)

    # Return config
    return config


def show(config: Config, full: bool = False, schema: str = None):
    """
    Print the command line arguments

    Args:
        config: The configuration object
        full: Show the full configuration (True or False)
        schema: Show the schema

    """
    if schema:
        if schema in ["."]:
            d = config.schema()
        elif schema.startswith("/definitions/"):
            schema = os.path.basename(schema)
            try:
                d = config.schema()["definitions"][schema]
            except Exception as e:
                raise RuntimeError(
                    "Unable to find definition '%s' in\n%s"
                    % (
                        schema,
                        "\n".join(
                            " - %s" % v
                            for v in sorted(config.schema()["definitions"].keys())
                        ),
                    )
                )
        else:
            raise RuntimeError("Unknown scheme value '%s' (see help)" % schema)
    else:
        d = config.model_dump(exclude_unset=not full)
    return yaml.safe_dump(d, indent=4)


def deepmerge(a: dict, b: dict) -> dict:
    """
    Perform a deep merge of two dictionaries

    Args:
        a: The first dictionary
        b: The second dictionary
    Returns:
        The merged dictionary

    """

    def deepmerge_internal(self, other):
        for key, value in other.items():
            if key in self:
                if isinstance(value, dict):
                    if self[key] is None:
                        self[key] = {}
                    deepmerge_internal(self[key], value)
                else:
                    self[key] = copy.deepcopy(value)
            else:
                self[key] = copy.deepcopy(value)
        return self

    return deepmerge_internal(copy.deepcopy(a), b)
