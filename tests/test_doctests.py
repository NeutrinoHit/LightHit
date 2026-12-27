"""The examples in the docstrings of the rewritten modules run and give their answers."""
import doctest
import importlib

import pytest

#: Modules whose docstring examples are checked.
MODULES = ["constants", "_version", "_memory", "_portable", "phase_functions", "_phase_function_numba", "medium", "model", "receiver",
           "geometry", "vmf", "hdf5_minimal", "shower_nodes", "figures.medium", "figures.vmf",
           "angular", "_angular_numba", "green", "single", "single_fast", "readout",
           "figures.green", "figures.readout",
           "g4_source", "sources", "emission", "_directed_flash_numba", "directed_flash", "track_arrival", "emission_cells", "cell_numbering",
           "figures.sources", "figures.directed_flash", "figures.emission_cells", "figures.muon_ge2", "figures.muon_primary_transport",
           "cache", "rotation", "directional", "_directional_numba", "figures.directional",
           "axial_source", "axial_fast", "band_fold", "figures.axial",
           "axial_slices", "transverse_stencil", "slice_channels", "basis_response", "basis_screen",
           "figures.shower_basis",
           "ge2_kernel_store", "shower_basis", "radial_tail", "hybrid_orders", "hybrid_basis",
           "spectral_hybrid", "spectral_bands", "near_field", "providers", "shower.ge2", "shower.api", "figures.shower_ge2",
           "_receiver_first_numba", "receiver_first", "receiver_first_fold", "receiver_adjoint",
           "receiver_vertex", "receiver_data", "_table_checkpoint", "figures.receiver_first",
           "direct_ring", "ring_cells", "streamed", "_direct_ring_numba", "_ring_light_numba", "_ring_strings_numba",
           "_spread_cone_numba", "_near_ring_numba", "_jit",
           "receiver_bank", "laser_table", "_atomic", "muon._surface_preview", "muon._surface_preview_mc", "muon._preview_positivity",
           "ballistic", "ballistic_fast", "prompt_reference", "validation.cells", "validation.beam_rte",
           "validation.beam_mc", "validation.pencil_experiment", "validation.pencil_plots",
           "receiver_time", "_receiver_screening", "_prompt_numba", "_receiver_first_groups", "_receiver_prompt_numba", "order1_unit",
           "_receiver_angle_cells", "_receiver_emission_geometry", "_receiver_acceptance_moments",
           "_receiver_first_lookup", "_receiver_band_first", "_receiver_segment_numba", "figures.order1",
           "receiver_first_rows", "receiver_first_atlas", "receiver_first_adaptive", "receiver_first_spectral",
           "receiver_geometry", "_receiver_geometry_lookup", "_receiver_geometry_fold", "receiver_segment",
           "receiver_prompt", "figures.receiver_atlas", "prompt", "prompt_pencils", "prompt_order0", "prompt_units",
           "prompt_response", "examples.glass_tables", "examples.pencil_validation", "examples.synthetic", "examples.flash", "baikal",
           "figures.flash_tables", "figures.table_builders", "figures.prompt",
           "muon.point_ge2", "muon.point_ge2_blas", "muon.positive_fluence", "muon.angular_preview", "muon.preview",
           "muon.adaptive_screen", "figures.muon_preview",
           "muon.muon_packets", "muon.line_light", "muon._halo_line_numba", "muon.halo_line", "muon._cone_line_numba", "muon.cone_line", "muon.secondary_first", "muon.secondary_parts",
           "muon.secondary_first_record", "muon.joint_source", "figures.muon_secondaries",
           "transport", "_flash_receiver", "muon.api", "muon.joint_muon", "muon.event_source", "muon.route_record", "muon.step_time",
           "muon.settings", "muon.secondary_light", "muon.secondary_ge2", "muon.packet_points", "muon.prepared_fold",
           "muon.axial_band", "muon.ge2_omission", "muon._ge2_omission_numba", "muon.data", "figures.muon_route", "muon.secondary_skip",
           "muon.packet_skip", "muon.first_charge_only", "muon.ge2_beta_response",
           "muon.ge2_charge_beta_atlas", "muon.first_charge_beta_atlas", "muon.filon_ge2",
           "muon._atlas_batch_numba", "muon.row_files", "muon.track_first_atlas", "muon.universal_primary",
           "muon.kernel_subset", "muon.track_pieces", "muon.primary_paths", "muon.primary_limits", "muon.direct_order1",
           "muon.primary_order1", "muon.direct_ge2", "muon.primary_ge2", "muon.primary_record", "muon.muon_integral", "muon.track_ge2_atlas",
           "muon.response_cubature",
           "muon.first_time_beta", "muon.track_first_primitive", "muon.track_ge2_primitive", "muon.track_first_bounds",
           "experimental.stationary_modes", "experimental.shell_mc", "experimental.halfspace_mc",
           "experimental.halfspace", "experimental.crossing_mc", "experimental.directional_reference",
           "experimental.halfspace_boundary", "experimental.plane_parallel",
           "experimental.segment_reference",
           "selftest", "bgvd", "cli", "event", "detector", "compact", "figures.compact", "viewer"]


#: Modules whose examples write their files with another package, and what they need.
NEEDS = {"hdf5_minimal": "h5py"}


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples(name):
    if name in NEEDS:
        pytest.importorskip(NEEDS[name])
    module = importlib.import_module(f"lighthit.{name}")
    result = doctest.testmod(module, optionflags=doctest.NORMALIZE_WHITESPACE)
    assert result.failed == 0
