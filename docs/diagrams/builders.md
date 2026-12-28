# Layer `builders`

Modules: `lighthit.receiver_bank`, `lighthit.laser_table`, `lighthit.muon._surface_preview`, `lighthit.muon._surface_preview_mc`, `lighthit.muon._preview_positivity`

## Inputs and products

```mermaid
flowchart LR
  build_receiver_bundle_in["Serialized model"] --> build_receiver_bundle["build_receiver_bundle"]
  build_receiver_bundle --> build_receiver_bundle_out["Runtime bundle and SHA256 inventory"]
  receiver_surface_in["Model, radial grid and unit-sphere geometry"] --> receiver_surface["receiver_surface"]
  receiver_surface --> receiver_surface_out["First-entry tables and directional bank"]
  prepare_receiver_bank_in["Optical bands, glass and frequency grid"] --> prepare_receiver_bank["prepare_receiver_bank"]
  prepare_receiver_bank --> prepare_receiver_bank_out["Directional receiver bank"]
  prepare_receiver_route_in["Model, directional bank and fold template"] --> prepare_receiver_route["prepare_receiver_route"]
  prepare_receiver_route --> prepare_receiver_route_out["RTE cache, GE2 pack and band fold"]
  build_ge2_charge_pack_in["Full GE2 pack"] --> build_ge2_charge_pack["build_ge2_charge_pack"]
  build_ge2_charge_pack --> build_ge2_charge_pack_out["Stationary GE2 pack"]
  build_positive_fluence_in["Model or fluence template"] --> build_positive_fluence["build_positive_fluence"]
  build_positive_fluence --> build_positive_fluence_out["preview-proposal.npz"]
  build_surface_preview_in["Proposal grid and Q1 and GE2 kernels"] --> build_surface_preview["build_surface_preview"]
  build_surface_preview --> build_surface_preview_out["surface-preview.npz"]
  build_track_first_atlas_in["Model and first-entry geometry"] --> build_track_first_atlas["build_track_first_atlas"]
  build_track_first_atlas --> build_track_first_atlas_out["Q1 and beta-time atlas rows"]
  validate_receiver_time_beta_in["Two beta-time atlases, model and geometry"] --> validate_receiver_time_beta["validate_receiver_time_beta"]
  validate_receiver_time_beta --> validate_receiver_time_beta_out["time-validation.json"]
  build_track_ge2_atlas_in["Model and directional bank and pack"] --> build_track_ge2_atlas["build_track_ge2_atlas"]
  build_track_ge2_atlas --> build_track_ge2_atlas_out["Frequency and stationary GE2 rows"]
  build_response_cubature_in["Model and first-entry geometry"] --> build_response_cubature["build_response_cubature"]
  build_response_cubature --> build_response_cubature_out["Wavelength cubature candidates"]
  validate_receiver_cubature_in["Wavelength cubature candidate and model"] --> validate_receiver_cubature["validate_receiver_cubature"]
  validate_receiver_cubature --> validate_receiver_cubature_out["surface-rule.npz and its report"]
  build_first_beta_charge_in["Q1 atlas, model, geometry and glass rule"] --> build_first_beta_charge["build_first_beta_charge"]
  build_first_beta_charge --> build_first_beta_charge_out["first-beta-charge.npz"]
  build_ge2_beta_charge_in["GE2 atlas, model, bank and pack"] --> build_ge2_beta_charge["build_ge2_beta_charge"]
  build_ge2_beta_charge --> build_ge2_beta_charge_out["beta-charge.npz"]
  laser_table_in["Model, flash wavelength and glass settings"] --> laser_table["laser_table"]
  laser_table --> laser_table_out["Directional flash table and laser-data.json"]
  export_receiver_bundle_in["Prepared model, arrays and route manifests"] --> export_receiver_bundle["export_receiver_bundle"]
  export_receiver_bundle --> export_receiver_bundle_out["Relocated runtime bundle"]
```

## Classes

```mermaid
classDiagram
  class _FrequencyBlock {
    band : int
    options : dict
  }
  class MomentEstimate {
    mean : np.ndarray
    standard_error : np.ndarray
  }
  class Prefix {
    path : np.ndarray
    directions : np.ndarray
    flights : np.ndarray
  }
  class ObserverBernsteinMap {
    moments : np.ndarray
    monomials : np.ndarray
  }
```

## Calls

```mermaid
flowchart LR
  subgraph receiver_bank [receiver_bank]
    receiver_bank_prepare_receiver_bank[prepare_receiver_bank]
    receiver_bank__validate_inputs[_validate_inputs]
    receiver_bank__reuse_manifest[_reuse_manifest]
    receiver_bank__builder_digest[_builder_digest]
    receiver_bank__signature[_signature]
    receiver_bank__block_ranges[_block_ranges]
    receiver_bank__block_file[_block_file]
    receiver_bank__frequency_blocks[_frequency_blocks]
    receiver_bank__has_signature[_has_signature]
    receiver_bank__is_complete[_is_complete]
    receiver_bank__lower_degree_block[_lower_degree_block]
    receiver_bank__save_atomically[_save_atomically]
    receiver_bank__solve_frequency_block[_solve_frequency_block]
    receiver_bank__solve_blocks[_solve_blocks]
    receiver_bank__join_bands[_join_bands]
  end
  subgraph laser_table [laser_table]
    laser_table_receiver_settings[receiver_settings]
    laser_table_frequency_grid[frequency_grid]
    laser_table_flash_kernel[flash_kernel]
    laser_table_build_table[build_table]
    laser_table_write_build_record[write_build_record]
    laser_table_declared_settings[declared_settings]
    laser_table_write_laser_manifest[write_laser_manifest]
    laser_table_check_written_table[check_written_table]
    laser_table_parse_arguments[parse_arguments]
    laser_table_main[main]
  end
  subgraph muon__surface_preview [muon._surface_preview]
    muon__surface_preview_cone_first_moments[cone_first_moments]
    muon__surface_preview_point_geometry[point_geometry]
    muon__surface_preview_band_weight[band_weight]
    muon__surface_preview_azimuth_map[azimuth_map]
    muon__surface_preview_pencil_frame[pencil_frame]
    muon__surface_preview_add_projected_moments[add_projected_moments]
    muon__surface_preview_interpolate_pencil_moments[interpolate_pencil_moments]
    muon__surface_preview_expand_meridian_moments[expand_meridian_moments]
  end
  subgraph muon__surface_preview_mc [muon._surface_preview_mc]
    muon__surface_preview_mc_positive_multiple_cell[positive_multiple_cell]
    muon__surface_preview_mc_sample_point_in_cell[sample_point_in_cell]
    muon__surface_preview_mc_sample_prefix_order[sample_prefix_order]
    muon__surface_preview_mc_henyey_greenstein_cosine[henyey_greenstein_cosine]
    muon__surface_preview_mc_perpendicular_axes[perpendicular_axes]
    muon__surface_preview_mc_sample_prefix[sample_prefix]
    muon__surface_preview_mc_rotate_onto_cone[rotate_onto_cone]
    muon__surface_preview_mc_prefix_enters_glass[prefix_enters_glass]
    muon__surface_preview_mc_pencil_axes[pencil_axes]
    muon__surface_preview_mc_first_tail[first_tail]
    muon__surface_preview_mc_mean_and_standard_error[mean_and_standard_error]
  end
  subgraph muon__preview_positivity [muon._preview_positivity]
    muon__preview_positivity_observer_bernstein_map[observer_bernstein_map]
    muon__preview_positivity_look_polynomial[look_polynomial]
    muon__preview_positivity_look_response_matrix[look_response_matrix]
    muon__preview_positivity_monomial_to_bernstein[monomial_to_bernstein]
    muon__preview_positivity_split_at_half[split_at_half]
    muon__preview_positivity_box_misses_disk[box_misses_disk]
    muon__preview_positivity_value_at_centre[value_at_centre]
    muon__preview_positivity_positive_on_disk[positive_on_disk]
    muon__preview_positivity_certified_moments[certified_moments]
  end
  _jit_njit([_jit.njit])
  _phase_function_numba_scattered_cosine([_phase_function_numba.scattered_cosine])
  _receiver_acceptance_moments_second_moment([_receiver_acceptance_moments.second_moment])
  _receiver_acceptance_moments_third_moment([_receiver_acceptance_moments.third_moment])
  _receiver_first_lookup_atlas_cell([_receiver_first_lookup.atlas_cell])
  _surface_preview_add_projected_moments([_surface_preview.add_projected_moments])
  _surface_preview_expand_meridian_moments([_surface_preview.expand_meridian_moments])
  _surface_preview_interpolate_pencil_moments([_surface_preview.interpolate_pencil_moments])
  cache_CacheGrid([cache.CacheGrid])
  directional_DirectionalCache([directional.DirectionalCache])
  green_SolverSettings([green.SolverSettings])
  receiver_SphereSurface([receiver.SphereSurface])
  receiver_vertex_ReceiverVertexConfig([receiver_vertex.ReceiverVertexConfig])
  laser_table_check_written_table --> laser_table_flash_kernel
  laser_table_main --> laser_table_build_table
  laser_table_main --> laser_table_check_written_table
  laser_table_main --> laser_table_declared_settings
  laser_table_main --> laser_table_flash_kernel
  laser_table_main --> laser_table_frequency_grid
  laser_table_main --> laser_table_parse_arguments
  laser_table_main --> laser_table_receiver_settings
  laser_table_main --> laser_table_write_build_record
  laser_table_main --> laser_table_write_laser_manifest
  muon__preview_positivity_box_misses_disk --> _jit_njit
  muon__preview_positivity_certified_moments --> _jit_njit
  muon__preview_positivity_certified_moments --> muon__preview_positivity_positive_on_disk
  muon__preview_positivity_look_response_matrix --> muon__preview_positivity_look_polynomial
  muon__preview_positivity_observer_bernstein_map --> muon__preview_positivity_look_response_matrix
  muon__preview_positivity_observer_bernstein_map --> muon__preview_positivity_monomial_to_bernstein
  muon__preview_positivity_positive_on_disk --> _jit_njit
  muon__preview_positivity_positive_on_disk --> muon__preview_positivity_box_misses_disk
  muon__preview_positivity_positive_on_disk --> muon__preview_positivity_split_at_half
  muon__preview_positivity_positive_on_disk --> muon__preview_positivity_value_at_centre
  muon__preview_positivity_split_at_half --> _jit_njit
  muon__preview_positivity_value_at_centre --> _jit_njit
  muon__surface_preview_add_projected_moments --> _jit_njit
  muon__surface_preview_add_projected_moments --> _receiver_acceptance_moments_second_moment
  muon__surface_preview_add_projected_moments --> _receiver_acceptance_moments_third_moment
  muon__surface_preview_azimuth_map --> _jit_njit
  muon__surface_preview_band_weight --> _jit_njit
  muon__surface_preview_cone_first_moments --> _jit_njit
  muon__surface_preview_cone_first_moments --> muon__surface_preview_add_projected_moments
  muon__surface_preview_cone_first_moments --> muon__surface_preview_azimuth_map
  muon__surface_preview_cone_first_moments --> muon__surface_preview_band_weight
  muon__surface_preview_cone_first_moments --> muon__surface_preview_expand_meridian_moments
  muon__surface_preview_cone_first_moments --> muon__surface_preview_interpolate_pencil_moments
  muon__surface_preview_cone_first_moments --> muon__surface_preview_pencil_frame
  muon__surface_preview_cone_first_moments --> muon__surface_preview_point_geometry
  muon__surface_preview_expand_meridian_moments --> _jit_njit
  muon__surface_preview_interpolate_pencil_moments --> _jit_njit
  muon__surface_preview_interpolate_pencil_moments --> _receiver_first_lookup_atlas_cell
  muon__surface_preview_mc_first_tail --> _jit_njit
  muon__surface_preview_mc_first_tail --> _surface_preview_add_projected_moments
  muon__surface_preview_mc_first_tail --> _surface_preview_expand_meridian_moments
  muon__surface_preview_mc_first_tail --> _surface_preview_interpolate_pencil_moments
  muon__surface_preview_mc_first_tail --> muon__surface_preview_mc_pencil_axes
  muon__surface_preview_mc_henyey_greenstein_cosine --> _jit_njit
  muon__surface_preview_mc_mean_and_standard_error --> _jit_njit
  muon__surface_preview_mc_pencil_axes --> _jit_njit
  muon__surface_preview_mc_perpendicular_axes --> _jit_njit
  muon__surface_preview_mc_positive_multiple_cell --> _jit_njit
  muon__surface_preview_mc_positive_multiple_cell --> muon__surface_preview_mc_mean_and_standard_error
  muon__surface_preview_mc_positive_multiple_cell --> muon__surface_preview_mc_prefix_enters_glass
  muon__surface_preview_mc_positive_multiple_cell --> muon__surface_preview_mc_rotate_onto_cone
  muon__surface_preview_mc_positive_multiple_cell --> muon__surface_preview_mc_sample_point_in_cell
  muon__surface_preview_mc_positive_multiple_cell --> muon__surface_preview_mc_sample_prefix
  muon__surface_preview_mc_positive_multiple_cell --> muon__surface_preview_mc_sample_prefix_order
  muon__surface_preview_mc_prefix_enters_glass --> _jit_njit
  muon__surface_preview_mc_prefix_enters_glass --> muon__surface_preview_mc_rotate_onto_cone
  muon__surface_preview_mc_rotate_onto_cone --> _jit_njit
  muon__surface_preview_mc_sample_point_in_cell --> _jit_njit
  muon__surface_preview_mc_sample_prefix --> _jit_njit
  muon__surface_preview_mc_sample_prefix --> _phase_function_numba_scattered_cosine
  muon__surface_preview_mc_sample_prefix --> muon__surface_preview_mc_henyey_greenstein_cosine
  muon__surface_preview_mc_sample_prefix --> muon__surface_preview_mc_perpendicular_axes
  muon__surface_preview_mc_sample_prefix_order --> _jit_njit
  muon__surface_preview_pencil_frame --> _jit_njit
  muon__surface_preview_point_geometry --> _jit_njit
  receiver_bank__frequency_blocks --> receiver_bank__block_file
  receiver_bank__frequency_blocks --> receiver_bank__block_ranges
  receiver_bank__frequency_blocks --> receiver_bank__signature
  receiver_bank__is_complete --> receiver_bank__has_signature
  receiver_bank__join_bands --> directional_DirectionalCache
  receiver_bank__join_bands --> receiver_bank__save_atomically
  receiver_bank__lower_degree_block --> receiver_bank__has_signature
  receiver_bank__solve_blocks --> receiver_bank__solve_frequency_block
  receiver_bank__solve_frequency_block --> cache_CacheGrid
  receiver_bank__solve_frequency_block --> green_SolverSettings
  receiver_bank__solve_frequency_block --> receiver_SphereSurface
  receiver_bank__solve_frequency_block --> receiver_bank__is_complete
  receiver_bank__solve_frequency_block --> receiver_bank__lower_degree_block
  receiver_bank__solve_frequency_block --> receiver_bank__save_atomically
  receiver_bank_prepare_receiver_bank --> receiver_bank__builder_digest
  receiver_bank_prepare_receiver_bank --> receiver_bank__frequency_blocks
  receiver_bank_prepare_receiver_bank --> receiver_bank__join_bands
  receiver_bank_prepare_receiver_bank --> receiver_bank__reuse_manifest
  receiver_bank_prepare_receiver_bank --> receiver_bank__solve_blocks
  receiver_bank_prepare_receiver_bank --> receiver_bank__validate_inputs
  receiver_bank_prepare_receiver_bank --> receiver_vertex_ReceiverVertexConfig
```
