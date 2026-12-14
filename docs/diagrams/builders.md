# Layer `builders`

Modules: `lighthit.receiver_bank`, `lighthit.muon._surface_preview`, `lighthit.muon._surface_preview_mc`, `lighthit.muon._preview_positivity`

## Inputs and products

```mermaid
flowchart LR
  build_receiver_bundle_in["Serialized model"] --> build_receiver_bundle["build_receiver_bundle"]
  build_receiver_bundle --> build_receiver_bundle_out["Runtime bundle and SHA256 inventory"]
  prepare_receiver_bank_in["Optical bands, glass and frequency grid"] --> prepare_receiver_bank["prepare_receiver_bank"]
  prepare_receiver_bank --> prepare_receiver_bank_out["Directional receiver bank"]
  build_ge2_charge_pack_in["Full GE2 pack"] --> build_ge2_charge_pack["build_ge2_charge_pack"]
  build_ge2_charge_pack --> build_ge2_charge_pack_out["Stationary GE2 pack"]
  build_positive_fluence_in["Model or fluence template"] --> build_positive_fluence["build_positive_fluence"]
  build_positive_fluence --> build_positive_fluence_out["preview-proposal.npz"]
  build_surface_preview_in["Proposal grid and Q1 and GE2 kernels"] --> build_surface_preview["build_surface_preview"]
  build_surface_preview --> build_surface_preview_out["surface-preview.npz"]
  build_track_first_atlas_in["Model and first-entry geometry"] --> build_track_first_atlas["build_track_first_atlas"]
  build_track_first_atlas --> build_track_first_atlas_out["Q1 and beta-time atlas rows"]
  build_track_ge2_atlas_in["Model and directional bank and pack"] --> build_track_ge2_atlas["build_track_ge2_atlas"]
  build_track_ge2_atlas --> build_track_ge2_atlas_out["Frequency and stationary GE2 rows"]
  build_response_cubature_in["Model and first-entry geometry"] --> build_response_cubature["build_response_cubature"]
  build_response_cubature --> build_response_cubature_out["Wavelength cubature candidates"]
  build_first_beta_charge_in["Q1 atlas, model, geometry and glass rule"] --> build_first_beta_charge["build_first_beta_charge"]
  build_first_beta_charge --> build_first_beta_charge_out["first-beta-charge.npz"]
  build_ge2_beta_charge_in["GE2 atlas, model, bank and pack"] --> build_ge2_beta_charge["build_ge2_beta_charge"]
  build_ge2_beta_charge --> build_ge2_beta_charge_out["beta-charge.npz"]
  build_glass_laser_in["Model, flash wavelength and glass settings"] --> build_glass_laser["build_glass_laser"]
  build_glass_laser --> build_glass_laser_out["Directional flash table and laser-data.json"]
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
  class ObserverBernsteinMap {
    moments : np.ndarray
    monomials : np.ndarray
  }
```

## Calls

```mermaid
flowchart LR
  subgraph receiver_bank [receiver_bank]
    receiver_bank__block[_block]
    receiver_bank_prepare_receiver_bank[prepare_receiver_bank]
    receiver_bank__validate_inputs[_validate_inputs]
    receiver_bank__reuse_manifest[_reuse_manifest]
    receiver_bank__builder_digest[_builder_digest]
    receiver_bank__frequency_blocks[_frequency_blocks]
    receiver_bank__solve_blocks[_solve_blocks]
    receiver_bank__join_bands[_join_bands]
  end
  subgraph muon__surface_preview [muon._surface_preview]
    muon__surface_preview_cone_first_moments[cone_first_moments]
    muon__surface_preview_interpolate_pencil_moments[interpolate_pencil_moments]
    muon__surface_preview_expand_meridian_moments[expand_meridian_moments]
  end
  subgraph muon__surface_preview_mc [muon._surface_preview_mc]
    muon__surface_preview_mc__rotate[_rotate]
    muon__surface_preview_mc_first_tail[first_tail]
    muon__surface_preview_mc_positive_multiple_cell[positive_multiple_cell]
    muon__surface_preview_mc__sample_prefix[_sample_prefix]
  end
  subgraph muon__preview_positivity [muon._preview_positivity]
    muon__preview_positivity_observer_bernstein_map[observer_bernstein_map]
    muon__preview_positivity__observer_monomials[_observer_monomials]
    muon__preview_positivity__monomial_to_bernstein[_monomial_to_bernstein]
    muon__preview_positivity__split[_split]
    muon__preview_positivity_positive_on_disk[positive_on_disk]
    muon__preview_positivity_certified_moments[certified_moments]
  end
  _receiver_acceptance_moments_second_moment([_receiver_acceptance_moments.second_moment])
  _receiver_acceptance_moments_third_moment([_receiver_acceptance_moments.third_moment])
  _receiver_first_lookup_atlas_cell([_receiver_first_lookup.atlas_cell])
  _surface_preview_expand_meridian_moments([_surface_preview.expand_meridian_moments])
  _surface_preview_interpolate_pencil_moments([_surface_preview.interpolate_pencil_moments])
  cache_CacheGrid([cache.CacheGrid])
  directional_DirectionalCache([directional.DirectionalCache])
  green_SolverSettings([green.SolverSettings])
  medium_Medium([medium.Medium])
  receiver_SphereSurface([receiver.SphereSurface])
  receiver_vertex_ReceiverVertexConfig([receiver_vertex.ReceiverVertexConfig])
  muon__preview_positivity_certified_moments --> muon__preview_positivity_positive_on_disk
  muon__preview_positivity_observer_bernstein_map --> muon__preview_positivity__monomial_to_bernstein
  muon__preview_positivity_observer_bernstein_map --> muon__preview_positivity__observer_monomials
  muon__preview_positivity_positive_on_disk --> muon__preview_positivity__split
  muon__surface_preview_cone_first_moments --> _receiver_acceptance_moments_second_moment
  muon__surface_preview_cone_first_moments --> _receiver_acceptance_moments_third_moment
  muon__surface_preview_cone_first_moments --> muon__surface_preview_expand_meridian_moments
  muon__surface_preview_cone_first_moments --> muon__surface_preview_interpolate_pencil_moments
  muon__surface_preview_interpolate_pencil_moments --> _receiver_first_lookup_atlas_cell
  muon__surface_preview_mc_first_tail --> _receiver_acceptance_moments_second_moment
  muon__surface_preview_mc_first_tail --> _receiver_acceptance_moments_third_moment
  muon__surface_preview_mc_first_tail --> _surface_preview_expand_meridian_moments
  muon__surface_preview_mc_first_tail --> _surface_preview_interpolate_pencil_moments
  muon__surface_preview_mc_positive_multiple_cell --> muon__surface_preview_mc__rotate
  muon__surface_preview_mc_positive_multiple_cell --> muon__surface_preview_mc__sample_prefix
  receiver_bank__block --> cache_CacheGrid
  receiver_bank__block --> green_SolverSettings
  receiver_bank__block --> medium_Medium
  receiver_bank__block --> receiver_SphereSurface
  receiver_bank__block --> receiver_vertex_ReceiverVertexConfig
  receiver_bank__join_bands --> directional_DirectionalCache
  receiver_bank__solve_blocks --> receiver_bank__block
  receiver_bank_prepare_receiver_bank --> receiver_bank__builder_digest
  receiver_bank_prepare_receiver_bank --> receiver_bank__frequency_blocks
  receiver_bank_prepare_receiver_bank --> receiver_bank__join_bands
  receiver_bank_prepare_receiver_bank --> receiver_bank__reuse_manifest
  receiver_bank_prepare_receiver_bank --> receiver_bank__solve_blocks
  receiver_bank_prepare_receiver_bank --> receiver_bank__validate_inputs
  receiver_bank_prepare_receiver_bank --> receiver_vertex_ReceiverVertexConfig
```
