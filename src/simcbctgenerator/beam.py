"""Physical CBCT beam: the detected spectrum and intensity of every detector column.

Each column sees the tube spectrum at its off-axis position (spekpy, which models the
anode heel effect and the inverse square law), attenuated by the flat filtration and an
aluminium bowtie along the oblique ray, and is detected by a CsI scintillator
(energy-integrating) or counted. The bowtie is a polynomial t(x) of the position x relative
to the central ray in the isocentre plane, so it stays attached to the tube for every FOV.
"""

from functools import lru_cache

import numpy as np

CSI_DENSITY = 4.51
AL_DENSITY = 2.699


def _mu(material, energies_kev, density=None):
    import xraydb

    return np.array([xraydb.material_mu(material, 1000.0 * e, density=density) for e in energies_kev]) / 10.0  # mm^-1


@lru_cache(maxsize=16)
def _columns(kvp, anode_angle, heel_direction, filters, detector, csi_mm, bowtie_poly, sdd, sid, x_mm, energies_kev):
    import spekpy as sp

    x = np.asarray(x_mm)
    energies = np.asarray(energies_kev)
    cos = sdd / np.hypot(sdd, x)
    coarse = np.linspace(x.min(), x.max(), 33)  # the tube spectrum varies smoothly across the fan
    tube = []
    for xc in coarse:
        s = sp.Spek(kvp=kvp, th=anode_angle, dk=1.0, x=float(heel_direction * xc / 10.0), z=sdd / 10.0, obli=False)
        tube.append(np.interp(energies, s.get_k(), s.get_spk(), left=0.0, right=0.0))
    tube = np.array(tube)
    photons = np.stack([np.interp(x, coarse, tube[:, k]) for k in range(len(energies))], 1)  # (columns, bins)
    path = sum(_mu(name, energies, density)[None] * mm for name, density, mm in filters) / cos[:, None]
    path = path + _mu("air", energies)[None] * sdd / cos[:, None]
    if bowtie_poly:
        t = np.clip(np.polyval(bowtie_poly, x * sid / sdd / 100.0), 0.0, None)
        path = path + _mu("Al", energies, AL_DENSITY)[None] * t[:, None] / cos[:, None]
    photons = photons * np.exp(-path)
    if detector == "energy_integrating":
        response = energies[None] * (1.0 - np.exp(-_mu("CsI", energies, CSI_DENSITY)[None] * csi_mm / cos[:, None]))
    else:
        response = np.ones_like(photons)
    signal = photons * response
    profile = signal.sum(1) * cos  # per detector pixel area
    return profile / profile.max(), signal / signal.sum(1, keepdims=True)


def column_beam(system_config, x_mm, energies_kev):
    """Relative intensity (columns,) and normalised detected spectrum (columns, bins).

    ``x_mm`` are the columns' offsets from the central ray on the panel (the BeamProfile
    frame), ``energies_kev`` the spectral bins of the projector's SpectralData.
    """
    physics = system_config.physics
    filters = []
    if physics.inherent_filtration_al_mm > 0:
        filters.append(("Al", AL_DENSITY, physics.inherent_filtration_al_mm))
    filters.append((physics.filtration_material, None, physics.filtration_mm))
    return _columns(
        float(physics.kv), float(physics.anode_angle), int(physics.heel_direction), tuple(filters),
        physics.detector_response, float(physics.csi_mm), tuple(physics.bowtie_poly or ()),
        float(system_config.effective_source_detector_distance), float(system_config.effective_source_origin_distance),
        tuple(float(v) for v in np.asarray(x_mm)), tuple(float(e) for e in energies_kev),
    )
