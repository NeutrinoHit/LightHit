#!/usr/bin/env python3
"""Export the runtime closure of checked first-entry tables without rebuilding.

All array bytes and primary-atlas manifests are preserved. Only directory
references in route/pack/beta-time manifests are relocated. --plan measures
the actual runtime closure; construction blocks and held-out build jobs are
not part of that closure.

Why
---
Make a relocatable runtime bundle from already prepared components. Tables
prepared in separate directories are reached through manifests that hold
paths. Copying the files the event routes read into the layout of
``build_receiver_bundle.py`` gives one directory that can be moved, checked
by ``build_receiver_bundle.py --check`` and used through ``LIGHTHIT_DATA``,
at the cost of a copy instead of a rebuild.

Notation
--------
======================  ================================================
term                    meaning and name in the code
======================  ================================================
source root             ``Export.source_root``: directory that contains
                        every file to be exported
runtime closure         ``Export.files``: the set of files reached by
                        following the shower and muon manifests,
                        including the arrays referenced by each pack and
                        atlas
document                ``Export.documents``: a JSON manifest rewritten
                        with the paths of the bundle
pack                    the order >= 2 coefficient arrays and their
                        ``pack.json``
atlas                   a directory of rows with a ``manifest.json``
beta-time manifest      ``first-time-beta.json``: the time atlases at
                        the anchor speeds
provenance              digests of the model and of the two source
                        manifests; the ``identity`` of the bundle
======================  ================================================

Method
------
1. **Plan** (:meth:`Export.plan`). Read the model and route manifests,
   resolve dependencies under the source root: the model, the pack, the
   directional tables the pack names, the wavelength fold, the first-entry
   tables, the muon atlases and charge tables, and the time atlases. The
   manifests whose paths change are prepared as documents.
2. **Copy** (:meth:`Export.run`). Copy arrays, each through a temporary
   file whose size and SHA256 are compared with the source, and record the
   completed copies, so that the same command resumes.
3. **Rewrite** relative paths: write the documents.
4. **Publish.** Use ``build_receiver_bundle.publish`` to check loading
   before writing ``bundle.json``.
5. **Verify** copied files against their SHA256 inventory.

See the table builders README for reference-machine timings.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import copy
import json
import os
import shutil
import sys

from lighthit._atomic import report_line
from build_receiver_bundle import (RECIPE, atomic_json, build_lock, check, digest, inventory, publish,
                                   verify_inventory)
from lighthit.muon import MuonData
from lighthit.receiver_data import encode_settings
from lighthit.shower import ShowerData

#: Directories of the first-entry tables (``build_receiver_bundle``, step 2).
FIRST_ENTRY_TABLES = ('q1-reference', 'q1-adaptive', 'geometry', 'geometry-primary', 'q1-bands')

#: Muon charge inputs: field of the muon manifest -> file below
#: ``tables/muon``, as ``build_receiver_bundle.publish`` names them.
MUON_FAST_INPUTS = (
    ('primary_first_beta', 'first-beta/first-beta-charge.npz'),
    ('primary_ge2_beta', 'ge2-beta/beta-charge.npz'),
    ('preview_atlas', 'surface-preview/surface-preview.npz'),
    ('preview_proposal_atlas', 'preview-proposal.npz'),
    ('primary_first_cubature', 'surface-rule.npz'),
)


def time_atlas_name(beta: float) -> str:
    """Directory of the time atlas of one anchor: ``time-beta`` and the digits of beta without the point.

    A whole beta is written without its fractional part, so the names are
    the ones ``build_receiver_bundle`` gives the time atlases
    (``time-beta1``, ``time-beta0999``).

    Examples
    --------
    >>> time_atlas_name(0.999), time_atlas_name(1.0), time_atlas_name(0.99999)
    ('time-beta0999', 'time-beta1', 'time-beta099999')
    """
    return 'time-beta' + str(beta).removesuffix('.0').replace('.', '')


class Export:
    """The closure of a prepared route and its copy into a bundle.

    Parameters
    ----------
    source_root : path
        Directory that must contain every exported file.
    output : path
        The bundle to write.

    Attributes
    ----------
    files : dict
        Destination relative to ``output`` -> resolved source file.
    documents : dict
        Destination relative to ``output`` -> JSON value written after the
        copies.
    """

    def __init__(self, source_root: str | Path, output: str | Path) -> None:
        self.source_root = Path(source_root).resolve()
        self.output = Path(output).resolve()
        self.files = {}
        self.documents = {}

    def source(self, path: str | Path) -> Path:
        """The resolved path of an existing file under the source root."""
        path = Path(path).resolve()
        if not path.is_relative_to(self.source_root):
            raise ValueError('source dependency escapes --source-root: ' + str(path))
        if not path.is_file():
            raise FileNotFoundError(str(path))
        return path

    def add(self, source: str | Path, name: str | Path) -> None:
        """Put a file into the closure under the relative destination ``name``."""
        source = self.source(source)
        name = Path(name)
        if name.is_absolute() or '..' in name.parts:
            raise ValueError('invalid export destination')
        key = str(name)
        if key in self.files and self.files[key] != source:
            raise ValueError('conflicting export destination')
        self.files[key] = source

    def document(self, name: str | Path, value: dict) -> None:
        """Schedule a JSON document for the destination ``name``."""
        self.documents[str(name)] = value

    def atlas(self, source: str | Path, destination: str | Path) -> None:
        """Add a complete track atlas: its manifest, the files of its rows and its joined charge file."""
        source = Path(source)
        manifest = json.loads(self.source(source / 'manifest.json').read_text())
        if manifest.get('status') != 'complete':
            raise ValueError('incomplete source track atlas')
        self.add(source / 'manifest.json', Path(destination) / 'manifest.json')
        for row in manifest['rows']:
            for key in ('file', 'charge_file'):
                if row.get(key):
                    self.add(source / row[key], Path(destination) / row[key])
        if manifest.get('charge_file'):
            name = manifest['charge_file']['file']
            self.add(source / name, Path(destination) / name)

    def _add_pack(self, shower: ShowerData, muon: MuonData) -> set:
        """Add the order >= 2 pack with renumbered arrays; returns the names of its directional tables.

        The key of a bundle of the pack starts with the names of the
        directional tables (``directional-<name>.npz`` of the RTE cache)
        its coefficients were solved on.
        """
        header = json.loads(self.source(shower.ge2_pack / 'pack.json').read_text())
        muon_header = json.loads(self.source(muon.ge2_pack / 'pack.json').read_text())
        if header != muon_header:
            raise ValueError('shower and muon must use the same prepared pack')
        packed = copy.deepcopy(header)
        cache_names = set()
        for i, item in enumerate(packed['bundles']):
            old = header['bundles'][i]['file']
            new = f'array-{i:03d}.npy'
            self.add(shower.ge2_pack / old, 'tables/ge2-pack/' + new)
            item['file'] = new
            cache_names.update(item['key'][0])
        self.document('tables/ge2-pack/pack.json', packed)
        return cache_names

    def _add_first_entry(self, shower: ShowerData, muon: MuonData) -> None:
        """Add the manifest and the arrays of every first-entry table."""
        first = Path(shower.kernel_settings['first_entry_tables'])
        if first != Path(muon.kernel_settings['first_entry_tables']):
            raise ValueError('Q1 roots differ between routes')
        for name in FIRST_ENTRY_TABLES:
            directory = first / name
            if not (directory / 'manifest.json').exists():
                raise FileNotFoundError(str(directory / 'manifest.json'))
            for path in sorted(directory.iterdir()):
                if path.name == 'manifest.json' or path.suffix == '.npy':
                    self.add(path, 'tables/first-entry/' + name + '/' + path.name)

    def _add_time_atlases(self, muon: MuonData) -> None:
        """Add the time atlases and schedule their manifest with the directories of the bundle."""
        original = json.loads(self.source(muon.primary_first_time_beta).read_text())
        time_manifest = copy.deepcopy(original)
        for node in time_manifest['nodes']:
            old = Path(muon.primary_first_time_beta).parent / node['directory']
            if digest(self.source(old / 'manifest.json')) != node['manifest_sha256']:
                raise ValueError('source beta-time anchor hash differs')
            name = time_atlas_name(node['beta'])
            self.atlas(old, 'tables/muon/' + name)
            node['directory'] = name
        time_manifest['source_manifest_sha256'] = digest(muon.primary_first_time_beta)
        self.document('tables/muon/first-time-beta.json', time_manifest)

    def plan(self, model: str | Path, shower_manifest: str | Path, muon_manifest: str | Path) -> dict:
        """Collect the runtime closure (step 1).

        Parameters
        ----------
        model : path
            Serialized model.
        shower_manifest, muon_manifest : path
            Route manifests of the prepared tables.

        Returns
        -------
        dict
            Provenance: ``model_sha256``, ``source_shower_manifest_sha256``,
            ``source_muon_manifest_sha256`` and ``model_code``. It becomes
            the ``identity`` of ``bundle.json``.
        """
        shower = ShowerData.load(self.source(shower_manifest))
        muon = MuonData.load(self.source(muon_manifest))
        # the model
        self.add(model, 'model/bgvd-model.npz')
        # the pack and the directional tables it names
        cache_names = self._add_pack(shower, muon)
        for name in sorted(cache_names):
            self.add(shower.rte_cache / f'directional-{name}.npz', f'tables/rte-cache/directional-{name}.npz')
        # the wavelength fold
        for name in ('folded.json', 'folded.npy'):
            self.add(shower.ge2_band_fold / name, 'tables/ge2-band-fold/' + name)
        # the first-entry tables
        self._add_first_entry(shower, muon)
        # the muon atlases and charge tables
        self.atlas(muon.primary_first_atlas, 'tables/muon/q1-atlas')
        self.atlas(muon.primary_ge2_atlas, 'tables/muon/ge2-atlas')
        for attribute, destination in MUON_FAST_INPUTS:
            source = getattr(muon, attribute)
            if source is None:
                raise ValueError('source route is missing a required fast input: ' + destination)
            self.add(source, 'tables/muon/' + destination)
        # the time atlases
        self._add_time_atlases(muon)
        # the pending shower manifest; build_receiver_bundle.publish checks
        # that the tables load and then writes the final manifests
        settings = dict(shower.kernel_settings, first_entry_tables=self.output / 'tables/first-entry')
        self.document('tables/shower-data.pending.json', dict(
            rte_cache='rte-cache', ge2_pack='ge2-pack', ge2_band_fold='ge2-band-fold',
            kernel_settings=encode_settings(settings, self.output / 'tables')))
        return dict(model_sha256=digest(model), source_shower_manifest_sha256=digest(shower_manifest),
                    source_muon_manifest_sha256=digest(muon_manifest),
                    model_code='first-entry runtime export; no array fitting')

    def _open_progress(self, state_path: Path, identity: dict) -> dict:
        """Read the record of completed copies, or start one in an empty output directory."""
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state['identity'] != identity:
                raise ValueError('export inputs changed; choose a new directory')
            return state
        if any(item.name != '.export' for item in self.output.iterdir()):
            raise FileExistsError('export output must be new or have a matching progress record')
        state = dict(identity=identity, copied={})
        atomic_json(state_path, state)
        return state

    @staticmethod
    def _copy_verified(source: Path, destination: Path, *, hardlink: bool) -> dict:
        """Copy or link one file and compare its size and SHA256 with the source; returns both."""
        with TemporaryDirectory(prefix='export-', dir=destination.parent) as directory:
            temporary = Path(directory) / 'data'
            if hardlink:
                try:
                    os.link(source, temporary)
                except OSError:
                    shutil.copyfile(source, temporary)
            else:
                shutil.copyfile(source, temporary)
            info = dict(size=source.stat().st_size, sha256=digest(source))
            if temporary.stat().st_size != info['size'] or digest(temporary) != info['sha256']:
                raise ValueError('export copy checksum differs')
            temporary.replace(destination)
        return info

    def run(self, provenance: dict, *, hardlink: bool = False) -> None:
        """Copy the closure and publish the bundle (steps 2 to 5).

        Parameters
        ----------
        provenance : dict
            Result of :meth:`plan`.
        hardlink : bool
            Link instead of copying where the file system allows.
        """
        root = self.output
        work = root / '.export'
        work.mkdir(parents=True, exist_ok=True)
        with build_lock(work):
            state_path = work / 'progress.json'
            mapping = {name: str(path.relative_to(self.source_root)) for name, path in self.files.items()}
            identity = dict(provenance=provenance, mapping=mapping, documents=self.documents)
            state = self._open_progress(state_path, identity)
            # 2. copy the arrays
            for name, source in self.files.items():
                destination = root / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                if name in state['copied']:
                    verify_inventory(root, {name: state['copied'][name]})
                    continue
                info = self._copy_verified(source, destination, hardlink=hardlink)
                state['copied'][name] = info
                atomic_json(state_path, state)
                report_line('COPIED', name, info['size'])
            # 3. write the manifests with the paths of the bundle
            for name, value in self.documents.items():
                atomic_json(root / name, value)
            # 4. load the routes, then publish the manifests and the inventory
            publish(root)
            atomic_json(root / 'bundle.json', dict(
                schema=RECIPE, complete=True, identity=provenance,
                validation_scope='byte-preserving export and runtime component loading; event check recorded separately',
                files=inventory(root, [root / 'model', root / 'tables'])))
            # 5. verify the published bundle
            check(root, quick=True)


def main(argv: list[str] | None = None) -> int:
    """Plan an export, report its size, and run it unless ``--plan`` is given."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('source-root', 'model', 'shower-data', 'muon-data', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--plan', action='store_true', help='report the closure without copying')
    parser.add_argument('--hardlink', action='store_true',
                        help='use same-volume links where possible; copied arrays are otherwise verified')
    args = parser.parse_args(argv)
    try:
        export = Export(args.source_root, args.output)
        provenance = export.plan(args.model, args.shower_data, args.muon_data)
        sizes = [path.stat().st_size for path in export.files.values()]
        report_line(json.dumps(dict(files=len(sizes), runtime_bytes=sum(sizes), largest_file_bytes=max(sizes),
                                    source=provenance)))
        if not args.plan:
            export.run(provenance, hardlink=args.hardlink)
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        report_line('Export stopped:', error, stream=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
