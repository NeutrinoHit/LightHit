"""Draw the classes and the calls of LightHit modules as Mermaid diagrams.

For every layer of the package (see ``LAYERS``) the script writes
``docs/diagrams/<layer>.md`` with two diagrams read from the source code:

1. *Classes*: every class of the layer with its fields (dataclass fields or
   attributes set in ``__init__``) and public methods; an arrow
   ``A --> B`` when a field of ``A`` is annotated with ``B``.
2. *Calls*: every module-level function and method of the layer as a node,
   grouped by module; an arrow ``f --> g`` when the body of ``f`` calls ``g``.
   Calls into other layers end on a node of that module, drawn once.

The diagrams are read from the code, so they change with it; running the
script is part of the acceptance of a rewritten module.

Usage::

    python scripts/diagrams.py                 # all layers
    python scripts/diagrams.py shower_nodes    # one module, printed
    python scripts/diagrams.py --layer commands  # write one layer
"""
from __future__ import annotations

import ast
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "lighthit"
OUT = ROOT / "docs" / "diagrams"

# Layers of the package, bottom-up; a module belongs to one layer.
LAYERS: dict[str, list[str]] = {
    "base": ["constants", "_version", "_memory", "_portable", "phase_functions",
             "_phase_function_numba", "medium", "model", "receiver",
             "geometry", "vmf", "hdf5_minimal"],
    "sources": ["g4_source", "sources", "emission", "track_arrival", "emission_cells", "cell_numbering"],
    "shower-nodes": ["shower_nodes"],
    "order0": ["direct_ring", "ring_cells", "_direct_ring_numba", "_ring_strings_numba", "_ring_light_numba",
               "_spread_cone_numba", "_near_ring_numba"],
    "rte": ["angular", "_angular_numba", "green", "single", "single_fast", "readout"],
    "tables": ["cache", "rotation", "directional", "_directional_numba"],
    "order2": ["axial_source", "axial_fast", "band_fold", "axial_slices", "transverse_stencil",
               "slice_channels", "basis_response", "basis_screen", "shower_basis", "ge2_kernel_store",
               "radial_tail", "hybrid_orders", "hybrid_basis", "spectral_hybrid", "spectral_bands",
               "shower.ge2", "near_field"],
    "receiver": ["receiver_first", "_receiver_first_numba", "receiver_first_fold", "receiver_adjoint",
                 "receiver_vertex", "receiver_data", "_table_checkpoint"],
    "order1": ["_prompt_numba", "prompt_pencils", "_receiver_angle_cells", "_receiver_emission_geometry",
               "_receiver_acceptance_moments", "_receiver_first_groups", "_receiver_prompt_numba", "_receiver_screening",
               "_receiver_first_lookup", "_receiver_band_first", "receiver_time", "_receiver_segment_numba",
               "receiver_first_rows", "receiver_first_atlas", "receiver_first_adaptive",
               "receiver_first_spectral", "receiver_geometry", "_receiver_geometry_lookup",
               "_receiver_geometry_fold", "order1_unit", "receiver_segment", "receiver_prompt", "prompt", "prompt_order0",
               "prompt_units", "prompt_response"],
    "commands": ["cli", "__main__", "providers", "compact", "selftest", "examples",
                 "examples.glass_tables", "examples.pencil_validation", "examples.synthetic", "examples.flash"],
    "routes": ["transport", "_flash_receiver", "directed_flash", "_directed_flash_numba", "shower", "shower.api", "shower.data", "streamed",
               "muon", "muon.api", "muon.event_source", "muon.joint_muon", "muon.route_record", "muon.data"],
    "muon": ["muon.optics_contract", "muon.primary_polyline", "muon.muon_integral", "muon.track_first_primitive",
             "muon.row_files", "muon.track_first_atlas", "muon._atlas_batch_numba", "muon.track_first_bounds",
             "muon.track_ge2_primitive", "muon.track_ge2_atlas", "muon.ge2_beta_response",
             "muon.ge2_charge_beta_atlas", "muon.first_charge_beta_atlas", "muon.first_time_beta",
             "muon.response_cubature", "muon.point_ge2", "muon.point_ge2_blas", "muon.positive_fluence", "muon.angular_preview",
             "muon.preview", "muon.adaptive_screen",
             "muon.step_time", "muon.settings", "muon.kernel_subset", "muon.prepared_fold",
             "muon.muon_packets", "muon.line_light", "muon._halo_line_numba", "muon.halo_line",
             "muon.secondary_parts", "muon.packet_skip", "muon.secondary_skip", "muon.secondary_first",
             "muon.secondary_first_record", "muon.joint_source", "muon.packet_points", "muon.axial_band",
             "muon._ge2_omission_numba", "muon.ge2_omission", "muon.secondary_ge2", "muon.secondary_light",
             "muon.filon_ge2", "muon.first_charge_only", "muon._cone_line_numba", "muon.cone_line",
             "muon.primary_limits", "muon.track_pieces", "muon.primary_paths", "muon.direct_order1",
             "muon.primary_order1", "muon.direct_ge2", "muon.primary_ge2", "muon.primary_record",
             "muon.universal_primary"],
    "builders": ["receiver_bank", "laser_table", "muon._surface_preview", "muon._surface_preview_mc",
                 "muon._preview_positivity"],
    "event": ["event", "bgvd", "baikal", "viewer", "__init__", "api"],
}

BUILDER_PRODUCTS = {
    "build_receiver_bundle": ("Serialized model", "Runtime bundle and SHA256 inventory"),
    "receiver_surface": ("Model, radial grid and unit-sphere geometry", "First-entry tables and directional bank"),
    "prepare_receiver_bank": ("Optical bands, glass and frequency grid", "Directional receiver bank"),
    "prepare_receiver_route": ("Model, directional bank and fold template", "RTE cache, GE2 pack and band fold"),
    "build_ge2_charge_pack": ("Full GE2 pack", "Stationary GE2 pack"),
    "build_positive_fluence": ("Model or fluence template", "preview-proposal.npz"),
    "build_surface_preview": ("Proposal grid and Q1 and GE2 kernels", "surface-preview.npz"),
    "build_track_first_atlas": ("Model and first-entry geometry", "Q1 and beta-time atlas rows"),
    "validate_receiver_time_beta": ("Two beta-time atlases, model and geometry", "time-validation.json"),
    "build_track_ge2_atlas": ("Model and directional bank and pack", "Frequency and stationary GE2 rows"),
    "build_response_cubature": ("Model and first-entry geometry", "Wavelength cubature candidates"),
    "validate_receiver_cubature": ("Wavelength cubature candidate and model", "surface-rule.npz and its report"),
    "build_first_beta_charge": ("Q1 atlas, model, geometry and glass rule", "first-beta-charge.npz"),
    "build_ge2_beta_charge": ("GE2 atlas, model, bank and pack", "beta-charge.npz"),
    "laser_table": ("Model, flash wavelength and glass settings", "Directional flash table and laser-data.json"),
    "export_receiver_bundle": ("Prepared model, arrays and route manifests", "Relocated runtime bundle"),
}


def builder_products_diagram() -> str:
    """First-entry table inputs and products in Mermaid flowchart syntax."""
    lines = ["flowchart LR"]
    for builder, (inputs, product) in BUILDER_PRODUCTS.items():
        lines.append(f'  {builder}_in["{inputs}"] --> {builder}["{builder}"]')
        lines.append(f'  {builder} --> {builder}_out["{product}"]')
    return "\n".join(lines)


@dataclass
class ModuleOutline:
    """Classes, functions and calls of one module, read from its source."""

    name: str
    classes: dict[str, list[str]] = field(default_factory=dict)
    class_links: list[tuple[str, str]] = field(default_factory=list)
    functions: list[str] = field(default_factory=list)
    calls: list[tuple[str, str]] = field(default_factory=list)
    imported: dict[str, str] = field(default_factory=dict)


def module_path(name: str) -> Path:
    """Source file of the module ``lighthit.<name>`` (dots for subpackages)."""
    path = PACKAGE.joinpath(*name.split("."))
    return path / "__init__.py" if path.is_dir() else path.with_suffix(".py")


def called_names(body: ast.AST, owner: str | None = None) -> list[str]:
    """Functions called in a body, as they are named in the module.

    ``f(...)`` gives ``f``; ``self.f(...)`` and ``cls.f(...)`` inside class
    ``owner`` give ``owner.f``; ``C.f(...)`` gives ``C.f``. Calls on other
    objects (``np.load``, ``path.save``) are left out: their target cannot be
    told from the source alone.
    """
    names = []
    for node in ast.walk(body):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            names.append(node.func.id)
        elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            qualifier = node.func.value.id
            if qualifier in ("self", "cls") and owner is not None:
                qualifier = owner
            names.append(f"{qualifier}.{node.func.attr}")
    return names


def outline(name: str) -> ModuleOutline:
    """Read the classes, functions and calls of one module."""
    tree = ast.parse(module_path(name).read_text())
    result = ModuleOutline(name)

    # 1. Names imported from other LightHit modules: name -> module.
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level > 0:
            source = (node.module or "").lstrip(".")
            for alias in node.names:
                result.imported[alias.asname or alias.name] = source

    # 2. Classes with fields and public methods.
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        members = []
        for item in node.body:
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                annotation = ast.unparse(item.annotation)
                members.append(f"{item.target.id} : {annotation}")
                for other in ast.walk(item.annotation):
                    if isinstance(other, ast.Name) and other.id[:1].isupper():
                        result.class_links.append((node.name, other.id))
            elif isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
                members.append(f"{item.name}()")
                result.functions.append(f"{node.name}.{item.name}")
                result.calls += [(f"{node.name}.{item.name}", callee)
                                 for callee in called_names(item, node.name)]
        result.classes[node.name] = members

    # 3. Module-level functions and their calls.
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            result.functions.append(node.name)
            result.calls += [(node.name, callee) for callee in called_names(node)]
    return result


def node_id(module: str, name: str) -> str:
    """Mermaid node identifier of a function of a module."""
    return f"{module}.{name}".replace(".", "_")


def class_diagram(outlines: list[ModuleOutline]) -> str:
    """Mermaid class diagram of the classes of the given modules."""
    lines = ["classDiagram"]
    known = {cls for o in outlines for cls in o.classes}
    for o in outlines:
        for cls, members in o.classes.items():
            lines.append(f"  class {cls} {{")
            lines += [f"    {member}" for member in members]
            lines.append("  }")
        for a, b in sorted(set(o.class_links)):
            if b in known and a != b:
                lines.append(f"  {a} --> {b}")
    return "\n".join(lines)


def call_diagram(outlines: list[ModuleOutline]) -> str:
    """Mermaid flowchart of the calls between functions of the given modules."""
    lines = ["flowchart LR"]
    local = {o.name: set(o.functions) for o in outlines}
    external = set()
    edges = []
    for o in outlines:
        own = set(o.functions)
        for caller, callee in o.calls:
            if callee in own and callee != caller:
                edges.append((node_id(o.name, caller), node_id(o.name, callee)))
            elif callee in o.classes:
                continue
            elif callee in o.imported:
                target = o.imported[callee]
                if target in local and callee in local[target]:
                    edges.append((node_id(o.name, caller), node_id(target, callee)))
                else:
                    external.add((target, callee))
                    edges.append((node_id(o.name, caller), node_id(target, callee)))
    for o in outlines:
        lines.append(f"  subgraph {o.name.replace('.', '_')} [{o.name}]")
        lines += [f"    {node_id(o.name, f)}[{f}]" for f in o.functions]
        lines.append("  end")
    for target, callee in sorted(external):
        lines.append(f"  {node_id(target, callee)}([{target}.{callee}])")
    lines += [f"  {a} --> {b}" for a, b in sorted(set(edges))]
    return "\n".join(lines)


def layer_page(layer: str, modules: list[str]) -> str:
    """Markdown page with both diagrams of a layer."""
    outlines = [outline(m) for m in modules]
    products = ("\n\n## Inputs and products\n\n```mermaid\n"
                + builder_products_diagram() + "\n```") if layer == "builders" else ""
    return (f"# Layer `{layer}`\n\nModules: "
            + ", ".join(f"`lighthit.{m}`" for m in modules)
            + (products or "\n\nGenerated by `scripts/diagrams.py` from the source code.") + "\n\n"
            + "## Classes\n\n```mermaid\n" + class_diagram(outlines) + "\n```\n\n"
            + "## Calls\n\n```mermaid\n" + call_diagram(outlines) + "\n```\n")


def main(argv: list[str]) -> None:
    if len(argv) == 2 and argv[0] == "--layer":
        layer = argv[1]
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{layer}.md").write_text(layer_page(layer, LAYERS[layer]))
        return
    if argv:
        print(layer_page(argv[0], argv))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for layer, modules in LAYERS.items():
        (OUT / f"{layer}.md").write_text(layer_page(layer, modules))


if __name__ == "__main__":
    main(sys.argv[1:])
