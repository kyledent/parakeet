#
# parakeet.simulate.exit_wave.py
#
# Copyright (C) 2019 Diamond Light Source and Rosalind Franklin Institute
#
# Author: James Parkhurst
#
# This code is distributed under the GPLv3 license, a copy of
# which is included in the root directory of this package.
#

import h5py
import logging
import numpy as np
import time
import parakeet.config
import parakeet.dqe
import parakeet.freeze
import parakeet.futures
import parakeet.inelastic
import parakeet.io
import parakeet.sample
import parakeet.sample.motion
import parakeet.seeding
import parakeet.simulate
from parakeet.config import Device
from parakeet.simulate.simulation import Simulation
from parakeet.simulate.engine import (
    SimulationEngine,
    SOLVENT_VOLUME_SIGMA_A,
    molecule_element_maps,
    molecule_path_map,
    nucleic_atoms,
    set_solvent_volume,
)
from parakeet.engine_check import engine_features
from parakeet.microscope import Microscope
from functools import singledispatch
from math import pi
from scipy.spatial.transform import Rotation as R


__all__ = ["exit_wave"]


# Get the logger
logger = logging.getLogger(__name__)


def resolve_ice_seed(simulation):
    """
    The simulation parameters with the ice's base seed resolved, once per run

    A configured seed is kept. With none, a fresh one is drawn when the engine
    can be seeded, so the run can be reproduced from its metadata; an engine
    that cannot be seeded leaves the ice unseeded, as before.

    """
    if simulation is None or not simulation.get("ice"):
        return simulation
    seed = simulation.get("seed")
    if seed is None and not engine_features()["grf_seed"]:
        return simulation
    return dict(simulation, seed=parakeet.seeding.resolve(seed))


class ExitWaveImageSimulator(object):
    """
    A class to do the actual simulation

    The simulation is structured this way because the input data to the
    simulation is large enough that it makes an overhead to creating the
    individual processes.

    """

    def __init__(
        self,
        microscope=None,
        sample=None,
        scan=None,
        simulation=None,
        particle_tracks=None,
        device="gpu",
        gpu_id=None,
    ):
        self.microscope = microscope
        self.sample = sample
        self.scan = scan
        self.simulation = resolve_ice_seed(simulation)
        self.particle_tracks = particle_tracks
        self.device = device
        self.gpu_id = gpu_id

    def __call__(self, index):
        """
        Simulate a single frame

        Args:
            simulation (object): The simulation object
            index (int): The frame number

        Returns:
            tuple: (angle, image)

        """

        # Get the specimen atoms
        logger.info(f"Simulating image {index+1}")

        # Get the rotation angle
        image_number = self.scan.image_number[index]
        fraction_number = self.scan.fraction_number[index]
        angle = self.scan.angles[index]
        axis = self.scan.axes[index]
        position = self.scan.position[index]
        orientation = self.scan.orientation[index]
        shift = self.scan.shift[index]
        drift = self.scan.shift_delta[index]
        beam_tilt_theta = self.scan.beam_tilt_theta[index]
        beam_tilt_phi = self.scan.beam_tilt_phi[index]
        exposure_time = self.scan.exposure_time[index]
        electrons_per_angstrom = self.scan.electrons_per_angstrom[index]

        # The field of view
        nx = self.microscope.detector.nx
        ny = self.microscope.detector.ny
        pixel_size = self.microscope.detector.pixel_size
        origin = np.array(self.microscope.detector.origin)
        margin = self.simulation["margin"]
        padding = self.simulation["padding"]
        x_fov = nx * pixel_size
        y_fov = ny * pixel_size
        # margin_offset = margin * pixel_size
        # padding_offset = padding * pixel_size
        offset = (padding + margin) * pixel_size

        # The Z centre
        z_centre = self.sample.centre[2]

        # Create the multem system configuration
        simulate = SimulationEngine(
            self.device,
            self.gpu_id,
            self.microscope,
            self.simulation["slice_thickness"],
            self.simulation["margin"] + self.simulation["padding"],
            "EWRS",
            z_centre,
            precision=self.simulation.get("precision", "float"),
        )

        # Set the specimen size
        simulate.input.spec_lx = x_fov + offset * 2
        simulate.input.spec_ly = y_fov + offset * 2
        simulate.input.spec_lz = self.sample.containing_box[1][2]

        # Set the beam tilt
        simulate.input.theta += beam_tilt_theta
        simulate.input.phi += beam_tilt_phi

        # Compute the B factor from the dose received by the end of this frame:
        # the sum over the frames up to and including it, since with a dose per
        # image the frames do not all receive the same
        if self.simulation["radiation_damage_model"]:
            cumulative_dose = float(self.scan.cumulative_dose[index])
            simulate.input.static_B_factor = (
                8 * pi**2 * self.simulation["sensitivity_coefficient"] * cumulative_dose
            )
        else:
            simulate.input.static_B_factor = 0

        # Set the atoms in the input after translating them for the offset
        atoms = self.sample.get_atoms()
        logger.info("Simulating with %d atoms" % atoms.data.shape[0])
        if len(atoms.data) > 0:
            coords = atoms.data[["x", "y", "z"]].to_numpy(copy=True)

            # If we have motion parameters then get the group indentifier and
            # add the difference in position
            if self.particle_tracks is not None:
                groups = atoms.data["group"]
                assert np.all(groups >= 0)
                coords += self.particle_tracks[
                    (int(image_number), int(fraction_number))
                ][groups]

            # Rotate the coordinates
            coords = (
                R.from_rotvec(orientation).apply(coords - self.sample.centre)
                + self.sample.centre
                - position
            ).astype("float32")

            # Update the coordinates
            atoms.data["x"] = coords[:, 0]
            atoms.data["y"] = coords[:, 1]
            atoms.data["z"] = coords[:, 2]

        # Select atoms in FOV
        fov_xmin = origin[0] - offset
        fov_xmax = fov_xmin + x_fov + 2 * offset
        fov_ymin = origin[1] - offset
        fov_ymax = fov_ymin + y_fov + 2 * offset
        if len(atoms.data) > 0:
            select = (
                (atoms.data["x"] >= fov_xmin)
                & (atoms.data["x"] <= fov_xmax)
                & (atoms.data["y"] >= fov_ymin)
                & (atoms.data["y"] <= fov_ymax)
            )
            atoms.data = atoms.data[select]

        # Translate for the detector
        simulate.input.spec_atoms = atoms.translate(
            (offset - origin[0], offset - origin[1], 0)
        ).to_multem(charges=parakeet.sample.engine_charges(atoms, self.simulation))
        logger.info("   Got spec atoms")

        if len(atoms.data) > 0:
            logger.debug(
                "Atoms X min/max: %.1f, %.1f",
                atoms.data["x"].min(),
                atoms.data["x"].max(),
            )
            logger.debug(
                "Atoms Y min/max: %.1f, %.1f",
                atoms.data["y"].min(),
                atoms.data["y"].max(),
            )
            logger.debug(
                "Atoms Z min/max: %.1f, %.1f",
                atoms.data["z"].min(),
                atoms.data["z"].max(),
            )

        if self.simulation["ice"] == True:
            # Get the masker
            masker = simulate.masker(
                index,
                pixel_size,
                origin,
                offset,
                orientation,
                position,
                self.sample,
                self.scan,
                self.simulation,
            )
            # Molecules displace the medium by their own volume (the atoms as given to the engine)
            set_solvent_volume(masker, atoms, self.simulation)

            # Run the simulation
            image = simulate.image(masker)

        else:
            # Run the simulation
            logger.info("Simulating")
            image = simulate.image()

        # Get the ideal image data
        # Multem outputs data in column major format. In C++ and Python we
        # generally deal with data in row major format so we must do a
        # transpose here.
        x0 = padding
        y0 = padding
        x1 = image.shape[1] - padding
        y1 = image.shape[0] - padding
        image = image[y0:y1, x0:x1]

        # Print some info
        psi_tot = np.abs(image) ** 2
        logger.info("Ideal image min/max: %f/%f" % (np.min(psi_tot), np.max(psi_tot)))

        # Get the timestamp
        timestamp = time.time()

        # Set the metaadata
        metadata = self.metadata[index]
        metadata["image_number"] = image_number
        metadata["fraction_number"] = fraction_number
        metadata["timestamp"] = timestamp
        metadata["tilt_alpha"] = angle
        metadata["tilt_axis_x"] = axis[0]
        metadata["tilt_axis_y"] = axis[1]
        metadata["tilt_axis_z"] = axis[2]
        metadata["shift_x"] = shift[0]
        metadata["shift_y"] = shift[1]
        metadata["stage_z"] = shift[2]
        metadata["shift_offset_x"] = drift[0]
        metadata["shift_offset_y"] = drift[1]
        metadata["stage_offset_z"] = drift[2]
        metadata["energy"] = self.microscope.beam.energy
        metadata["theta"] = self.microscope.beam.theta
        metadata["phi"] = self.microscope.beam.phi
        metadata["image_size_x"] = nx
        metadata["image_size_y"] = ny
        metadata["ice"] = self.simulation["ice"]
        seed = self.simulation.get("seed") if self.simulation["ice"] else None
        metadata["seed"] = -1 if seed is None else seed
        metadata["grf_seed"] = (
            -1 if seed is None else parakeet.seeding.grf_seed(seed, image_number)
        )
        metadata["damage_model"] = self.simulation["radiation_damage_model"]
        metadata["sensitivity_coefficient"] = self.simulation["sensitivity_coefficient"]
        metadata["exposure_time"] = exposure_time
        metadata["dose"] = electrons_per_angstrom

        # The molecules' projected volume, for their inelastic path in the optics
        sigma_path = float(
            self.simulation.get("solvent_volume_sigma_A") or SOLVENT_VOLUME_SIGMA_A
        )
        extras = {}
        if self.simulation.get("molecule_elastic_out"):
            # each element's areal density and the molecules' displaced path, for
            # their elastic loss outside the aperture in the optics
            extras["molecule_path_all_A"] = molecule_path_map(
                atoms,
                offset - origin[0],
                offset - origin[1],
                pixel_size,
                padding,
                image.shape,
                sigma_A=sigma_path,
            )
            for z, density in molecule_element_maps(
                atoms,
                offset - origin[0],
                offset - origin[1],
                pixel_size,
                padding,
                image.shape,
                sigma_A=sigma_path,
            ).items():
                extras["molecule_atoms_Z%d_per_A2" % z] = density
        if self.simulation.get("molecule_inelastic_ratio"):
            nucleic = (
                nucleic_atoms(atoms) if len(atoms.data) else np.zeros(0, dtype=bool)
            )
            for name, sel in (("protein", ~nucleic), ("nucleic", nucleic)):
                extras["molecule_path_%s_A" % name] = molecule_path_map(
                    atoms,
                    offset - origin[0],
                    offset - origin[1],
                    pixel_size,
                    padding,
                    image.shape,
                    sigma_A=sigma_path,
                    select=sel,
                )
            logger.info(
                "Molecule paths: %d protein/other and %d nucleic atoms"
                % (int((~nucleic).sum()), int(nucleic.sum()))
            )
        elif self.simulation.get("molecule_inelastic_mfp_A"):
            path = molecule_path_map(
                atoms,
                offset - origin[0],
                offset - origin[1],
                pixel_size,
                padding,
                image.shape,
                sigma_A=sigma_path,
            )
            logger.info(
                "Molecule path: mean %.4g A, max %.4g A" % (path.mean(), path.max())
            )
            extras["molecule_path_A"] = path
        if extras:
            return (index, image, metadata, extras)

        # Compute the image scaled with Poisson noise
        return (index, image, metadata)


def simulation_factory(
    microscope: Microscope,
    sample: parakeet.sample.Sample,
    scan: parakeet.scan.Scan,
    motion: dict = None,
    simulation: dict = None,
    multiprocessing: dict = None,
) -> Simulation:
    """
    Create the simulation

    Args:
        microscope (object); The microscope object
        sample (object): The sample object
        scan (object): The scan object
        motion: The motion parameters
        simulation (object): The simulation parameters
        multiprocessing (object): The multiprocessing parameters

    Returns:
        object: The simulation object

    """

    def get_particle_tracks():

        # If motion parameters are none then don't do anything
        if motion is None:
            return None

        # Get the atoms
        atoms = sample.get_atoms()

        # Get the unique atom groups. This should correspond to the individual
        # particles
        groups = np.array(list(set(atoms.data["group"])))
        assert np.all(groups >= 0)

        # Loop through the groups and get the mean positions of the atoms
        position = []
        for group in groups:
            select = atoms.data["group"] == group
            xc = np.mean(atoms.data[select]["x"])
            yc = np.mean(atoms.data[select]["y"])
            zc = np.mean(atoms.data[select]["z"])
            position.append((xc, yc, zc))
        position = np.array(position)

        # Save the first position
        position0 = position.copy()

        # Create some random directions
        direction = np.random.uniform(-np.pi, np.pi, size=position.shape[0])

        # Get the motion parameters
        global_drift = motion["global_drift"]
        interaction_range = motion["interaction_range"]
        velocity = motion["velocity"]
        noise_magnitude = np.radians(motion["noise_magnitude"])

        # For each image number and fraction update the particle position and
        # save the difference in position w.r.t the original particle position
        particle_tracks = {}
        for image_number, fraction_number, angle in zip(
            scan.image_number, scan.fraction_number, scan.angles
        ):
            position, direction = (
                parakeet.sample.motion.update_particle_position_and_direction(
                    position,
                    direction,
                    global_drift,
                    interaction_range,
                    velocity,
                    noise_magnitude,
                )
            )
            particle_tracks[(image_number, fraction_number)] = position - position0

        # Return the motion dictionary
        return particle_tracks

    # Get the margin
    margin = 0 if simulation is None else simulation.get("margin", 0)

    # Check multiprocessing settings
    if multiprocessing is None:
        multiprocessing = {"device": "gpu", "nproc": 1, "gpu_id": 0}
    else:
        assert multiprocessing["nproc"] in [None, 1]
        assert len(multiprocessing["gpu_id"]) == 1

    # Create the simulation
    return Simulation(
        image_size=(
            microscope.detector.nx + 2 * margin,
            microscope.detector.ny + 2 * margin,
        ),
        pixel_size=microscope.detector.pixel_size,
        scan=scan,
        simulate_image=ExitWaveImageSimulator(
            microscope=microscope,
            sample=sample,
            scan=scan,
            simulation=simulation,
            particle_tracks=get_particle_tracks(),
            device=multiprocessing["device"],
            gpu_id=multiprocessing["gpu_id"][0],
        ),
    )


@singledispatch
def exit_wave(
    config_file,
    sample_file: str,
    exit_wave_file: str,
    device: Device = None,
    nproc: int = None,
    gpu_id: list = None,
):
    """
    Simulate the exit wave from the sample

    Args:
        config_file: The config filename
        sample_file: The sample filename
        exit_wave_file: The exit wave filename
        device: The device to run on (cpu or gpu)
        nproc: The number of processes
        gpu_id: The list of gpu ids

    """

    # Load the full configuration
    config = parakeet.config.load(config_file)

    # Set the command line args in a dict
    if device is not None:
        config.multiprocessing.device = device
    if nproc is not None:
        config.multiprocessing.nproc = nproc
    if gpu_id is not None:
        config.multiprocessing.gpu_id = gpu_id

    # Print some options
    parakeet.config.show(config)

    # Create the sample
    logger.info(f"Loading sample from {sample_file}")
    sample = parakeet.sample.load(sample_file)

    # The exit wave file
    _exit_wave_Config(config, sample, exit_wave_file)


@exit_wave.register(parakeet.config.Config)
def _exit_wave_Config(
    config: parakeet.config.Config, sample: parakeet.sample.Sample, exit_wave_file: str
):
    """
    Simulate the exit wave from the sample

    Args:
        config: The config object
        sample: The sample object
        exit_wave_file: The exit wave filename

    """

    def get_particle_positions(particle_tracks, sample, scan):

        # Get the atoms
        atoms = sample.get_atoms()

        # If no groups then return centre of mass
        if "groups" not in atoms.data:
            position = [sample.centre]
            return position

        # Get the unique atom groups. This should correspond to the individual
        # particles
        groups = np.array(list(set(atoms.data["group"])))
        assert np.all(groups >= 0)

        # Loop through the groups and get the mean positions of the atoms
        position = []
        for group in groups:
            select = atoms.data["group"] == group
            xc = np.mean(atoms.data[select]["x"])
            yc = np.mean(atoms.data[select]["y"])
            zc = np.mean(atoms.data[select]["z"])
            position.append((xc, yc, zc))
        position = np.array(position)

        # Save the first position
        position0 = position.copy()

        # If no tracks just return original positions
        if particle_tracks is None:
            return position0

        # For each image number and fraction update the particle position and
        # save the difference in position w.r.t the original particle position
        particle_positions = []
        for image_number, fraction_number, angle in zip(
            scan.image_number, scan.fraction_number, scan.angles
        ):
            delta = particle_tracks[(image_number, fraction_number)]
            particle_positions.append(position0 + delta)

        # Return the motion dictionary
        return np.array(particle_positions)

    # Create the microscope
    microscope = parakeet.microscope.new(config.microscope)

    # Create the scan
    if config.scan.step_pos == "auto":
        radius = sample.shape_radius
        config.scan.step_pos = config.scan.step_angle * radius * pi / 180.0
    scan = parakeet.scan.new(
        electrons_per_angstrom=microscope.beam.electrons_per_angstrom,
        **config.scan.model_dump(),
    )

    # Create the simulation
    simulation = simulation_factory(
        microscope,
        sample,
        scan,
        motion=config.sample.model_dump()["motion"],
        simulation=config.simulation.model_dump(),
        multiprocessing=config.multiprocessing.model_dump(),
    )

    # Create the writer
    logger.info(f"Opening file: {exit_wave_file}")
    writer = parakeet.io.new(
        exit_wave_file,
        shape=simulation.shape,
        pixel_size=simulation.pixel_size,
        dtype=np.complex64,
    )

    # The engine's precision, for the record (the per-image header is a fixed
    # schema, so it goes on the file)
    precision = config.simulation.precision
    logger.info("Multislice precision: %s" % precision)
    # Only the NeXus/HDF5 writer has a file to put it on; an MRC writer's
    # handle is an mrcfile memmap, which has no entries or attributes
    handle = getattr(writer, "handle", None)
    if isinstance(handle, h5py.Group) and "entry" in handle:
        handle["entry"].attrs["simulation_precision"] = precision

    # Set the particle positions
    writer.particle_positions = get_particle_positions(
        simulation.simulate_image.particle_tracks, sample, scan
    )

    # Run the simulation
    simulation.simulate_image.metadata = writer.header
    simulation.run(writer)
