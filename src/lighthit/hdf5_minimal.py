"""A read-only reader of the HDF5 layout of the Geant4 step files.

Why
---
The Geant4 steps (:mod:`lighthit.g4_source`) are stored as HDF5, and ``h5py``
cannot be installed in every environment LightHit runs in. This module reads
the one layout these files have, and nothing more: files written with the
default ("earliest") settings of libhdf5, with one-dimensional datasets of
fixed-size numbers, strings or compounds of them. :func:`read_dataset` uses
``h5py`` when it is installed and this reader otherwise; both give the same
array (``tests/test_hdf5_minimal.py``). Nothing here writes HDF5.

Notation
--------
=====================  ===============================================
name in the code       meaning
=====================  ===============================================
``offset_size``        bytes of a file address (8 in these files)
``length_size``        bytes of a length field (8 in these files)
symbol table entry     link of a group to an object: name in the
                       local heap, address of the object header, and
                       for a group the addresses of its B-tree and heap
object header          list of messages that describe one object
message                typed record of a header: dataspace (shape),
                       datatype, data layout, filter pipeline, ...
chunk                  piece of a chunked dataset, found by a B-tree
=====================  ===============================================

Method
------
The structures and their fields follow the *HDF5 File Format Specification
Version 3.0* (The HDF Group), sections II-IV:

1. **Superblock** (version 0): the signature ``\\x89HDF\\r\\n\\x1a\\n``, the
   sizes of addresses and lengths, and the symbol table entry of the root
   group.
2. **Groups**: a group's version-1 B-tree (signature ``TREE``, node type 0)
   leads to symbol table nodes (``SNOD``) of symbol table entries; their
   names are strings in the group's local heap (``HEAP``). A path
   ``event_0/tracks`` is followed link by link.
3. **Object header** (version 1): 16 bytes of prefix, then messages of
   8 bytes of head (type, size, flags) and a body. A continuation message
   (type 0x0010) points to the next block of messages.
4. **Dataset**: from its messages the shape (dataspace, type 0x0001,
   version 1), the element type (datatype, 0x0003: fixed-point,
   floating-point, string, compound of versions 1-3 by section IV.A.2.d;
   libhdf5 writes version 1 in the earliest layout, and
   ``tests/test_hdf5_minimal.py`` re-encodes it as versions 2 and 3), the
   storage (data layout, 0x0008, version 3: contiguous, compact or chunked)
   and the filters (filter pipeline, 0x000B).
5. **Data**: contiguous and compact data are mapped directly. The chunks of
   a chunked dataset are found by a B-tree of node type 1 and decoded by
   undoing the filters in reverse order: deflate (1), shuffle (2) and
   fletcher32 (3; the checksum is dropped unchecked). Any other filter
   raises.

Datasets of more than one dimension are read only when contiguous.
"""
from __future__ import annotations

from dataclasses import dataclass
from os import PathLike

import numpy as np

__all__ = ["File", "read_dataset"]

#: The first 8 bytes of every HDF5 file (step 1).
SIGNATURE = b"\x89HDF\r\n\x1a\n"

# Datatype classes (step 4).
CLASS_FIXED_POINT, CLASS_FLOATING_POINT, CLASS_STRING, CLASS_COMPOUND = 0, 1, 3, 6

# Header message types (step 4).
MESSAGE_DATASPACE = 0x0001
MESSAGE_DATATYPE = 0x0003
MESSAGE_LAYOUT = 0x0008
MESSAGE_FILTERS = 0x000B
MESSAGE_CONTINUATION = 0x0010

# Filters of a pipeline (step 5).
FILTER_DEFLATE, FILTER_SHUFFLE, FILTER_FLETCHER32 = 1, 2, 3

#: Bytes of the prefix of a version-1 object header (step 3).
OBJECT_HEADER_PREFIX = 16


def _unpack(buffer, offset: int, size: int) -> int:
    """Little-endian unsigned integer of ``size`` bytes at ``offset``."""
    return int.from_bytes(buffer[offset:offset + size], "little")


@dataclass
class ObjectHeader:
    """The messages of one object header (step 3 of the module docstring).

    Attributes
    ----------
    messages : dict[int, list[tuple[int, int]]]
        For every message type, the (position of the body, size of the body)
        of each message of that type.
    """
    messages: dict

    def one(self, kind: int) -> tuple[int, int]:
        """The single message of type ``kind``; a ValueError if there is not exactly one."""
        values = self.messages.get(kind, [])
        if len(values) != 1:
            raise ValueError(f"Expected exactly one message of type {kind}, got {len(values)}")
        return values[0]


class File:
    """An open HDF5 file, read through ``numpy.memmap``.

    Parameters
    ----------
    path : str or Path
        The file.

    Example
    -------
    A file written by ``h5py`` in the earliest layout:

    >>> import tempfile, h5py
    >>> directory = tempfile.TemporaryDirectory()
    >>> path = directory.name + "/steps.h5"
    >>> with h5py.File(path, "w", libver="earliest") as f:
    ...     _ = f.create_dataset("event_0/energy", data=np.arange(3.0))
    >>> steps = File(path)
    >>> steps.groups(), steps.dataset("event_0/energy").tolist()
    (['event_0'], [0.0, 1.0, 2.0])
    >>> del steps; directory.cleanup()
    """

    def __init__(self, path: str | PathLike) -> None:
        # 1. superblock version 0
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        raw = memoryview(self.data)
        if bytes(raw[:8]) != SIGNATURE:
            raise ValueError("Not an HDF5 file")
        if raw[8] != 0:
            raise ValueError("Only superblock version 0 is supported here")
        self.raw = raw
        self.offset_size = raw[13]
        self.length_size = raw[14]
        # the root group's symbol table entry follows 24 bytes and four addresses
        root_entry = 24 + 4 * self.offset_size
        self.root = self._symbol_entry(root_entry)

    # -- fields -------------------------------------------------------------

    def _offset(self, position):
        """Address at ``position``; None for the undefined address (all bits set)."""
        value = _unpack(self.raw, position, self.offset_size)
        undefined = (1 << (8 * self.offset_size)) - 1
        return None if value == undefined else value

    def _length(self, position):
        """Length field at ``position``."""
        return _unpack(self.raw, position, self.length_size)

    def _c_string_end(self, position):
        """Position of the NUL that ends the string at ``position``."""
        end = position
        while self.raw[end] != 0:
            end += 1
        return end

    # -- 2. groups ----------------------------------------------------------

    def _symbol_entry(self, position):
        """Symbol table entry at ``position``: name offset, header address, and B-tree and heap of a group."""
        size = self.offset_size
        entry = {"name_offset": _unpack(self.raw, position, size),
                 "header": _unpack(self.raw, position + size, size),
                 "cache_type": _unpack(self.raw, position + 2 * size, 4)}
        scratch = position + 2 * size + 8
        if entry["cache_type"] == 1:
            entry["btree"] = _unpack(self.raw, scratch, size)
            entry["heap"] = _unpack(self.raw, scratch + size, size)
        return entry

    def _heap_name(self, heap_address, name_offset):
        """Link name at ``name_offset`` in the data segment of a local heap."""
        if bytes(self.raw[heap_address:heap_address + 4]) != b"HEAP":
            raise ValueError("Local heap signature missing")
        data = self._offset(heap_address + 8 + 2 * self.length_size)
        start = data + name_offset
        return bytes(self.raw[start:self._c_string_end(start)]).decode("utf-8")

    def _symbol_nodes(self, btree_address):
        """Addresses of the symbol table nodes below a group B-tree."""
        if bytes(self.raw[btree_address:btree_address + 4]) != b"TREE":
            raise ValueError("B-tree signature missing")
        node_type = self.raw[btree_address + 4]
        level = self.raw[btree_address + 5]
        used = _unpack(self.raw, btree_address + 6, 2)
        if node_type != 0:
            raise ValueError("Expected a group B-tree")
        # keys (lengths) alternate with child addresses after the two sibling addresses
        position = btree_address + 8 + 2 * self.offset_size
        children = []
        for _ in range(used):
            position += self.length_size
            children.append(self._offset(position))
            position += self.offset_size
        if level == 0:
            return children
        below = []
        for child in children:
            below.extend(self._symbol_nodes(child))
        return below

    def _group_links(self, entry):
        """Names of the links of a group, mapped to their symbol table entries."""
        links = {}
        for node in self._symbol_nodes(entry["btree"]):
            if bytes(self.raw[node:node + 4]) != b"SNOD":
                raise ValueError("Symbol table node signature missing")
            count = _unpack(self.raw, node + 6, 2)
            stride = 2 * self.offset_size + 24
            for index in range(count):
                child = self._symbol_entry(node + 8 + index * stride)
                links[self._heap_name(entry["heap"], child["name_offset"])] = child
        return links

    # -- 3. object header ---------------------------------------------------

    def _object_header(self, address):
        """Messages of a version-1 object header and of its continuation blocks."""
        if self.raw[address] != 1:
            raise ValueError("Only version 1 object headers are supported here")
        count = _unpack(self.raw, address + 2, 2)
        first_block = (address + OBJECT_HEADER_PREFIX, _unpack(self.raw, address + 8, 4))
        blocks = [first_block]
        messages = {}
        read = 0
        while blocks and read < count:
            position, size = blocks.pop(0)
            end = position + size
            while position < end and read < count:
                kind = _unpack(self.raw, position, 2)
                body_size = _unpack(self.raw, position + 2, 2)
                body = position + 8
                if kind == MESSAGE_CONTINUATION:
                    blocks.append((self._offset(body), self._length(body + self.offset_size)))
                else:
                    messages.setdefault(kind, []).append((body, body_size))
                position = body + body_size
                read += 1
        return ObjectHeader(messages)

    # -- 4. dataset messages ------------------------------------------------

    def _datatype(self, position):
        """NumPy dtype and element size of a datatype message (fixed, float, string, compound)."""
        first = self.raw[position]
        version, kind = first >> 4, first & 0x0F
        bits = bytes(self.raw[position + 1:position + 4])
        size = _unpack(self.raw, position + 4, 4)
        properties = position + 8
        byte_order = ">" if bits[0] & 0x01 else "<"
        if kind == CLASS_FIXED_POINT:
            signed = bool(bits[0] & 0x08)
            return np.dtype(f"{byte_order}{'i' if signed else 'u'}{size}"), size
        if kind == CLASS_FLOATING_POINT:
            return np.dtype(f"{byte_order}f{size}"), size
        if kind == CLASS_STRING:
            return np.dtype(f"S{size}"), size
        if kind != CLASS_COMPOUND:
            raise ValueError(f"Unsupported datatype class {kind}")

        members = _unpack(bits, 0, 2)
        names, formats, offsets = [], [], []
        cursor = properties
        for _ in range(members):
            end = self._c_string_end(cursor)
            name = bytes(self.raw[cursor:end]).decode("utf-8")
            cursor, member_offset = self._compound_member_offset(
                cursor=cursor, name_end=end, version=version, size=size)
            member_type, _ = self._datatype(cursor)
            cursor += self._datatype_span(cursor)
            names.append(name)
            formats.append(member_type)
            offsets.append(member_offset)
        return np.dtype({"names": names, "formats": formats,
                         "offsets": offsets, "itemsize": size}), size

    def _compound_member_offset(self, cursor: int, name_end: int, version: int,
                                size: int) -> tuple[int, int]:
        """Position of a compound member's datatype and the member's byte offset.

        Section IV.A.2.d of the specification, class 6 (compound), member
        fields after the name:

        * version 1: the name NUL-padded to a multiple of 8 bytes, the byte
          offset (4 bytes), dimensionality (1), reserved (3), dimension
          permutation (4), reserved (4) and four dimension sizes (16);
        * version 2: the name NUL-padded to a multiple of 8 bytes, the byte
          offset (4 bytes);
        * version 3: the name not padded, the byte offset in the fewest bytes
          that hold the size of the compound.

        Returns
        -------
        (int, int)
            Position of the member's datatype and the member's byte offset.
        """
        padded_end = cursor + (name_end - cursor + 8) // 8 * 8
        if version == 1:
            member_offset = _unpack(self.raw, padded_end, 4)
            return padded_end + 4 + 1 + 3 + 4 + 4 + 16, member_offset
        if version == 2:
            return padded_end + 4, _unpack(self.raw, padded_end, 4)
        if version == 3:
            width = max(1, (max(size, 1).bit_length() + 7) // 8)
            return name_end + 1 + width, _unpack(self.raw, name_end + 1, width)
        raise ValueError(f"Unsupported compound datatype version {version}")

    def _datatype_span(self, position):
        """Bytes of a datatype message, with its properties and members."""
        first = self.raw[position]
        version, kind = first >> 4, first & 0x0F
        size = _unpack(self.raw, position + 4, 4)
        if kind == CLASS_FIXED_POINT:
            return 8 + 4            # bit offset, bit precision
        if kind == CLASS_STRING:
            return 8
        if kind == CLASS_FLOATING_POINT:
            return 8 + 12           # bit offset, precision, exponent and mantissa fields, bias
        if kind != CLASS_COMPOUND:
            raise ValueError(f"Unsupported datatype class {kind}")
        members = _unpack(bytes(self.raw[position + 1:position + 4]), 0, 2)
        cursor = position + 8
        for _ in range(members):
            end = self._c_string_end(cursor)
            cursor, _ = self._compound_member_offset(
                cursor=cursor, name_end=end, version=version, size=size)
            cursor += self._datatype_span(cursor)
        return cursor - position

    def _filters(self, position):
        """The filter pipeline, as a list of (filter id, client data)."""
        version = self.raw[position]
        count = self.raw[position + 1]
        filters = []
        if version == 1:
            cursor = position + 8
            for _ in range(count):
                identifier = _unpack(self.raw, cursor, 2)
                name_length = _unpack(self.raw, cursor + 2, 2)
                values = _unpack(self.raw, cursor + 6, 2)
                cursor += 8 + name_length
                data = [_unpack(self.raw, cursor + 4 * i, 4) for i in range(values)]
                cursor += 4 * values + (4 if values % 2 else 0)
                filters.append((identifier, data))
        elif version == 2:
            cursor = position + 2
            for _ in range(count):
                identifier = _unpack(self.raw, cursor, 2)
                cursor += 2
                name_length = 0 if identifier < 256 else _unpack(self.raw, cursor, 2)
                if identifier >= 256:
                    cursor += 2
                values = _unpack(self.raw, cursor + 2, 2)
                cursor += 4 + name_length
                data = [_unpack(self.raw, cursor + 4 * i, 4) for i in range(values)]
                cursor += 4 * values
                filters.append((identifier, data))
        else:
            raise ValueError("Unsupported filter pipeline message")
        return filters

    def _dataspace(self, position):
        """Shape of a version-1 dataspace message."""
        version = self.raw[position]
        rank = self.raw[position + 1]
        if version != 1:
            raise ValueError("Only version 1 dataspace messages are supported here")
        return tuple(self._length(position + 8 + index * self.length_size)
                     for index in range(rank))

    def _layout(self, position):
        """Storage of a dataset from a version-3 data layout message."""
        version = self.raw[position]
        if version not in (1, 2, 3):
            raise ValueError("Unsupported data layout message")
        if version == 3:
            kind = self.raw[position + 1]
            body = position + 2
            if kind == 1:
                return {"class": "contiguous", "address": self._offset(body),
                        "size": self._length(body + self.offset_size)}
            if kind == 2:
                # dimensionality: the rank of the dataset + 1, the last is the element size
                dimensionality = self.raw[body]
                address = self._offset(body + 1)
                dims = [_unpack(self.raw, body + 1 + self.offset_size + 4 * i, 4)
                        for i in range(dimensionality)]
                return {"class": "chunked", "address": address, "dims": dims}
            if kind == 0:
                size = _unpack(self.raw, body, 2)
                return {"class": "compact", "address": body + 2, "size": size}
        raise ValueError("Only version 3 data layout messages are supported here")

    # -- 5. data ------------------------------------------------------------

    @staticmethod
    def _undo_filters(payload, filters, itemsize):
        """One chunk with its filters undone, the last applied first."""
        import zlib
        for identifier, data in reversed(filters):
            if identifier == FILTER_DEFLATE:
                payload = zlib.decompress(bytes(payload))
            elif identifier == FILTER_SHUFFLE:
                # byte k of every element was stored in the k-th block
                width = data[0] if data else itemsize
                if width > 1:
                    block = np.frombuffer(payload, dtype=np.uint8)
                    count = len(block) // width
                    head = block[:count * width].reshape(width, count).T.reshape(-1)
                    payload = head.tobytes() + block[count * width:].tobytes()
            elif identifier == FILTER_FLETCHER32:
                payload = bytes(payload)[:-4]
            else:
                raise ValueError(f"Unsupported HDF5 filter {identifier}")
        return payload

    def _chunk_addresses(self, address, rank):
        """Leaves of a chunk B-tree: (chunk offsets, stored size, address)."""
        if address is None:
            return []
        if bytes(self.raw[address:address + 4]) != b"TREE":
            raise ValueError("Chunk B-tree signature missing")
        if self.raw[address + 4] != 1:
            raise ValueError("Expected a raw-data chunk B-tree")
        level = self.raw[address + 5]
        used = _unpack(self.raw, address + 6, 2)
        position = address + 8 + 2 * self.offset_size
        # key: chunk size (4), filter mask (4), one 8-byte offset per dimension
        key_size = 8 + 8 * rank
        entries = []
        for _ in range(used):
            size = _unpack(self.raw, position, 4)
            offsets = [_unpack(self.raw, position + 8 + 8 * i, 8) for i in range(rank)]
            child = self._offset(position + key_size)
            entries.append((offsets, size, child))
            position += key_size + self.offset_size
        if level == 0:
            return entries
        below = []
        for _, _, child in entries:
            below.extend(self._chunk_addresses(child, rank))
        return below

    def dataset(self, path: str) -> np.ndarray:
        """The dataset at the slash-separated ``path`` (steps 2-5 of the module docstring).

        Parameters
        ----------
        path : str
            For example ``"event_0/tracks"``.

        Returns
        -------
        array
            Contiguous and compact data are a read-only view of the file;
            chunked data a new array.
        """
        # 2. follow the path
        entry = self.root
        parts = [part for part in path.strip("/").split("/") if part]
        for name in parts:
            links = self._group_links(entry)
            if name not in links:
                raise KeyError(f"{name} not found; have {sorted(links)}")
            entry = links[name]
            if "btree" not in entry and name != parts[-1]:
                raise KeyError(f"{name} is not a group")

        # 3-4. shape, type, storage and filters
        header = self._object_header(entry["header"])
        filters = (self._filters(header.one(MESSAGE_FILTERS)[0])
                   if MESSAGE_FILTERS in header.messages else [])
        shape = self._dataspace(header.one(MESSAGE_DATASPACE)[0])
        dtype, _ = self._datatype(header.one(MESSAGE_DATATYPE)[0])
        layout = self._layout(header.one(MESSAGE_LAYOUT)[0])
        count = int(np.prod(shape)) if shape else 1

        # 5. data
        if layout["class"] in ("contiguous", "compact"):
            if filters:
                raise ValueError("A filtered contiguous dataset is not expected")
            block = np.frombuffer(self.data, dtype=dtype, count=count, offset=layout["address"])
            return block.reshape(shape)
        if len(shape) != 1:
            raise ValueError("Only one-dimensional chunked datasets are supported here")
        values = np.zeros(count, dtype=dtype)
        chunk = layout["dims"][0]
        for offsets, size, address in self._chunk_addresses(layout["address"], len(shape) + 1):
            start = offsets[0]
            length = min(chunk, count - start)
            if length <= 0:
                continue
            payload = memoryview(self.data)[address:address + size]
            if filters:
                payload = self._undo_filters(payload, filters, dtype.itemsize)
            values[start:start + length] = np.frombuffer(payload, dtype=dtype, count=length)
        return values.reshape(shape)

    def groups(self, path: str = "") -> list[str]:
        """Sorted names of the links in the group at ``path`` (the root by default)."""
        entry = self.root
        for name in [part for part in path.strip("/").split("/") if part]:
            entry = self._group_links(entry)[name]
        return sorted(self._group_links(entry))


def read_dataset(path: str | PathLike, dataset: str) -> np.ndarray:
    """One dataset of an HDF5 file: with ``h5py`` when it is installed, else with :class:`File`.

    Parameters
    ----------
    path : str or Path
        The file.
    dataset : str
        Slash-separated path of the dataset in the file.

    Returns
    -------
    array
        The values of the dataset, of its shape and element type.

    Example
    -------
    >>> import tempfile, h5py
    >>> directory = tempfile.TemporaryDirectory()
    >>> path = directory.name + "/steps.h5"
    >>> with h5py.File(path, "w") as f:
    ...     _ = f.create_dataset("event_0/count", data=np.arange(4))
    >>> read_dataset(path, "event_0/count").tolist()
    [0, 1, 2, 3]
    >>> directory.cleanup()
    """
    try:
        import h5py
    except ImportError:
        return File(path).dataset(dataset)
    with h5py.File(path, "r") as handle:
        return handle[dataset][...]
