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
   fletcher32 (3; the checksum is dropped unchecked). A filter that the
   filter mask of a chunk marks as not applied is skipped. Any other filter
   raises.

Datasets of more than one dimension are read only when contiguous or
compact; chunked datasets must be one-dimensional.

Positions inside a structure are written next to the code as the fields of
the specification, with their sizes in bytes; ``O`` is ``offset_size``
and ``L`` is ``length_size``.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from os import PathLike
from typing import NamedTuple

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

#: Position of the byte "size of offsets" in the superblock (II.A, step 1); "size of lengths" follows.
SUPERBLOCK_OFFSET_SIZE_POSITION = 13

#: Bytes of the superblock before its four addresses (II.A): signature 8, four version bytes, offset size,
#: length size, reserved 1, group leaf node K 2, group internal node K 2, file consistency flags 4.
SUPERBLOCK_FIXED_BYTES = 24

#: Bytes of a symbol table entry besides the two addresses (III.C): cache type 4, reserved 4, scratch pad 16.
SYMBOL_ENTRY_FIXED_BYTES = 24

#: Cache type of a symbol table entry whose scratch pad holds the B-tree and heap addresses of a group (III.C).
CACHE_TYPE_GROUP = 1


def _unpack(buffer, offset: int, size: int) -> int:
    """Little-endian unsigned integer of ``size`` bytes at ``offset``.

    Example
    -------
    >>> _unpack(b"\\x01\\x02\\x03", 1, 2)
    770
    """
    return int.from_bytes(buffer[offset:offset + size], "little")


class Message(NamedTuple):
    """Where the body of one header message lies in the file (step 3)."""
    position: int      #: byte position of the body
    size: int          #: bytes of the body


@dataclass
class ObjectHeader:
    """The messages of one object header (step 3 of the module docstring).

    Attributes
    ----------
    messages : dict[int, list[Message]]
        For every message type, the :class:`Message` of each message of that type.
    """
    messages: dict[int, list[Message]]

    def one(self, kind: int) -> Message:
        """The single message of type ``kind``; a ValueError if there is not exactly one.

        Example
        -------
        >>> ObjectHeader({3: [Message(position=100, size=24)]}).one(3)
        Message(position=100, size=24)
        """
        values = self.messages.get(kind, [])
        if len(values) != 1:
            raise ValueError(f"Expected exactly one message of type {kind}, got {len(values)}")
        return values[0]


@dataclass
class SymbolEntry:
    """A link of a group to an object (III.C of the specification; step 2).

    Attributes
    ----------
    name_offset : int
        Offset of the link name in the data segment of the local heap of the group.
    header_address : int
        Address of the object header of the linked object.
    btree_address : int or None
        For a group, the address of its B-tree; ``None`` for a dataset.
    heap_address : int or None
        For a group, the address of its local heap; ``None`` for a dataset.
    """
    name_offset: int
    header_address: int
    btree_address: int | None = None
    heap_address: int | None = None

    @property
    def is_group(self) -> bool:
        """Whether the entry carries the B-tree and heap of a group.

        Example
        -------
        >>> SymbolEntry(name_offset=8, header_address=96).is_group
        False
        >>> SymbolEntry(name_offset=8, header_address=96, btree_address=136, heap_address=680).is_group
        True
        """
        return self.btree_address is not None


@dataclass
class Layout:
    """The storage of a dataset (data layout message, version 3; step 4).

    Attributes
    ----------
    storage : str
        ``"contiguous"``, ``"compact"`` or ``"chunked"``.
    address : int or None
        Contiguous: address of the data; compact: position of the data inside
        the message; chunked: address of the chunk B-tree.
    size : int or None
        Bytes of the data (contiguous and compact); ``None`` when chunked.
    chunk_dims : list of int or None
        Chunked: the chunk sizes per dimension, the last the element size in
        bytes; ``None`` otherwise.
    """
    storage: str
    address: int | None
    size: int | None = None
    chunk_dims: list[int] | None = None


class Filter(NamedTuple):
    """One filter of a pipeline (step 4)."""
    identifier: int         #: ``FILTER_DEFLATE``, ``FILTER_SHUFFLE``, ...
    data: list[int]         #: client data values (shuffle: the element size)


class ChunkLeaf(NamedTuple):
    """One chunk of a chunk B-tree: its place, its stored size and address (step 5)."""
    offsets: list[int]      #: offset of the chunk in every dimension, in elements; the last is the element dimension
    size: int               #: bytes of the chunk as stored (after the filters)
    filter_mask: int        #: bit ``i`` set: filter ``i`` of the pipeline was not applied to this chunk
    address: int | None     #: address of the stored chunk


class DatasetDescription(NamedTuple):
    """What the header messages of a dataset say (step 4)."""
    shape: tuple[int, ...]
    dtype: np.dtype
    layout: Layout
    filters: list[Filter]


class File:
    """An open HDF5 file, read through ``numpy.memmap``.

    Parameters
    ----------
    path : str or Path
        The file.

    Attributes
    ----------
    data : numpy.memmap
        The whole file as bytes (``uint8``).
    raw : memoryview
        The same bytes as a memory view, for slicing without copies.
    offset_size, length_size : int
        Bytes of a file address and of a length field, from the superblock.
    root : SymbolEntry
        The root group.

    Raises
    ------
    ValueError
        The file is not HDF5, or its superblock is not of version 0.

    Example
    -------
    A file that is not HDF5 is refused (no ``h5py`` needed):

    >>> import tempfile
    >>> directory = tempfile.TemporaryDirectory()
    >>> path = directory.name + "/text.h5"
    >>> _ = open(path, "wb").write(b"not an hdf5 file at all")
    >>> File(path)
    Traceback (most recent call last):
    ValueError: Not an HDF5 file
    >>> directory.cleanup()

    A file written by ``h5py`` in the earliest layout (needs ``h5py`` only to
    write the example):

    >>> import tempfile, h5py
    >>> directory = tempfile.TemporaryDirectory()
    >>> path = directory.name + "/steps.h5"
    >>> with h5py.File(path, "w", libver="earliest") as f:
    ...     _ = f.create_dataset("event_0/energy", data=np.arange(3.0))
    >>> steps = File(path)
    >>> steps.groups(), steps.dataset("event_0/energy").tolist()
    (['event_0'], [0.0, 1.0, 2.0])
    >>> del steps
    >>> directory.cleanup()
    """

    def __init__(self, path: str | PathLike) -> None:
        # 1. superblock version 0 (II.A)
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        raw = memoryview(self.data)
        if bytes(raw[:8]) != SIGNATURE:
            raise ValueError("Not an HDF5 file")
        if raw[8] != 0:
            raise ValueError("Only superblock version 0 is supported here")
        self.raw = raw
        self.offset_size = raw[SUPERBLOCK_OFFSET_SIZE_POSITION]
        self.length_size = raw[SUPERBLOCK_OFFSET_SIZE_POSITION + 1]
        # the root group's symbol table entry follows the fixed bytes and four addresses
        # (base address, free-space info, end of file, driver information)
        root_entry = SUPERBLOCK_FIXED_BYTES + 4 * self.offset_size
        self.root = self._symbol_entry(root_entry)

    # -- fields -------------------------------------------------------------

    def _offset(self, position: int) -> int | None:
        """Address at ``position``; None for the undefined address (all bits set)."""
        value = _unpack(self.raw, position, self.offset_size)
        undefined = (1 << (8 * self.offset_size)) - 1
        return None if value == undefined else value

    def _length(self, position: int) -> int:
        """Length field at ``position``."""
        return _unpack(self.raw, position, self.length_size)

    def _c_string_end(self, position: int) -> int:
        """Position of the NUL that ends the string at ``position``."""
        end = position
        while self.raw[end] != 0:
            end += 1
        return end

    @property
    def _symbol_entry_bytes(self) -> int:
        """Bytes of one symbol table entry: name offset L, header address O, then the fixed part (III.C)."""
        return self.length_size + self.offset_size + SYMBOL_ENTRY_FIXED_BYTES

    # -- 2. groups ----------------------------------------------------------

    def _symbol_entry(self, position: int) -> SymbolEntry:
        """Symbol table entry at ``position`` (III.C).

        Fields: link name offset L, object header address O, cache type 4,
        reserved 4, scratch pad 16. For cache type 1 the scratch pad holds
        the address of the group's B-tree O and of its local heap O.
        """
        name_offset = _unpack(self.raw, position, self.length_size)
        header_address = _unpack(self.raw, position + self.length_size, self.offset_size)
        cache_type_position = position + self.length_size + self.offset_size
        cache_type = _unpack(self.raw, cache_type_position, 4)
        scratch_pad = cache_type_position + 4 + 4
        if cache_type != CACHE_TYPE_GROUP:
            return SymbolEntry(name_offset=name_offset, header_address=header_address)
        return SymbolEntry(name_offset=name_offset, header_address=header_address,
                           btree_address=_unpack(self.raw, scratch_pad, self.offset_size),
                           heap_address=_unpack(self.raw, scratch_pad + self.offset_size, self.offset_size))

    def _heap_name(self, heap_address: int, name_offset: int) -> str:
        """Link name at ``name_offset`` in the data segment of a local heap.

        Local heap (III.D): signature ``HEAP`` 4, version 1, reserved 3, data
        segment size L, offset of the free list L, address of the data segment O.
        """
        if bytes(self.raw[heap_address:heap_address + 4]) != b"HEAP":
            raise ValueError("Local heap signature missing")
        data_segment = self._offset(heap_address + 8 + 2 * self.length_size)
        start = data_segment + name_offset
        return bytes(self.raw[start:self._c_string_end(start)]).decode("utf-8")

    def _symbol_nodes(self, btree_address: int) -> list[int]:
        """Addresses of the symbol table nodes below a group B-tree.

        Version-1 B-tree (III.A.1): signature ``TREE`` 4, node type 1, node
        level 1, entries used 2, address of the left sibling O and of the
        right sibling O; then key L, child O, key L, child O, ..., key L.
        """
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

    def _group_links(self, entry: SymbolEntry) -> dict[str, SymbolEntry]:
        """Names of the links of a group, mapped to their symbol table entries.

        Symbol table node (III.B): signature ``SNOD`` 4, version 1, reserved 1,
        number of symbols 2, then the symbol table entries.
        """
        links = {}
        for node in self._symbol_nodes(entry.btree_address):
            if bytes(self.raw[node:node + 4]) != b"SNOD":
                raise ValueError("Symbol table node signature missing")
            count = _unpack(self.raw, node + 6, 2)
            for index in range(count):
                child = self._symbol_entry(node + 8 + index * self._symbol_entry_bytes)
                links[self._heap_name(entry.heap_address, child.name_offset)] = child
        return links

    def _entry_at(self, path: str) -> SymbolEntry:
        """The symbol table entry at the slash-separated ``path``, following it link by link (step 2).

        Raises
        ------
        KeyError
            A name of the path is not a link of its group, or an inner name is not a group.
        """
        entry = self.root
        names = [name for name in path.strip("/").split("/") if name]
        for position, name in enumerate(names):
            if not entry.is_group:
                raise KeyError(f"{names[position - 1]} is not a group")
            links = self._group_links(entry)
            if name not in links:
                raise KeyError(f"{name} not found; have {sorted(links)}")
            entry = links[name]
        return entry

    # -- 3. object header ---------------------------------------------------

    def _object_header(self, address: int) -> ObjectHeader:
        """Messages of a version-1 object header and of its continuation blocks.

        Version-1 object header (IV.A.1.a): version 1, reserved 1, number of
        messages 2, object reference count 4, header size 4, reserved 4
        (16 bytes with the padding). A message: type 2, body size 2, flags 1,
        reserved 3, body. A continuation body: address O, length L.
        """
        if self.raw[address] != 1:
            raise ValueError("Only version 1 object headers are supported here")
        count = _unpack(self.raw, address + 2, 2)
        first_block = (address + OBJECT_HEADER_PREFIX, _unpack(self.raw, address + 8, 4))
        blocks = [first_block]
        messages: dict[int, list[Message]] = {}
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
                    messages.setdefault(kind, []).append(Message(position=body, size=body_size))
                position = body + body_size
                read += 1
        return ObjectHeader(messages)

    # -- 4. dataset messages ------------------------------------------------

    def _datatype(self, position: int) -> np.dtype:
        """NumPy dtype of a datatype message (fixed, float, string, compound).

        Datatype message (IV.A.2.d): class and version 1 (version in the high
        four bits, class in the low four), class bit field 3, size 4, then the
        properties. Bit 0 of the bit field is the byte order (set: big endian),
        bit 3 of a fixed-point type the sign. A compound keeps its number of
        members in the bits 0-15 of the bit field.
        """
        first = self.raw[position]
        version, kind = first >> 4, first & 0x0F
        bits = bytes(self.raw[position + 1:position + 4])
        size = _unpack(self.raw, position + 4, 4)
        properties = position + 8
        byte_order = ">" if bits[0] & 0x01 else "<"
        if kind == CLASS_FIXED_POINT:
            signed = bool(bits[0] & 0x08)
            return np.dtype(f"{byte_order}{'i' if signed else 'u'}{size}")
        if kind == CLASS_FLOATING_POINT:
            return np.dtype(f"{byte_order}f{size}")
        if kind == CLASS_STRING:
            return np.dtype(f"S{size}")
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
            member_type = self._datatype(cursor)
            cursor += self._datatype_span(cursor)
            names.append(name)
            formats.append(member_type)
            offsets.append(member_offset)
        return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": size})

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

        The name of :math:`L` characters with its NUL is :math:`L + 1` bytes,
        padded to a multiple of 8: :math:`\\lceil (L + 1)/8 \\rceil \\cdot 8 =
        \\lfloor (L + 8)/8 \\rfloor \\cdot 8`, and ``name_end - cursor`` is
        :math:`L`. The fewest bytes that hold ``size`` are
        :math:`\\lceil \\mathrm{bit\\_length}/8 \\rceil`, at least 1.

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

    def _datatype_span(self, position: int) -> int:
        """Bytes of a datatype message, with its properties and members (IV.A.2.d)."""
        first = self.raw[position]
        version, kind = first >> 4, first & 0x0F
        size = _unpack(self.raw, position + 4, 4)
        if kind == CLASS_FIXED_POINT:
            return 8 + 4            # head 8; bit offset 2, bit precision 2
        if kind == CLASS_STRING:
            return 8                # head 8; no properties
        if kind == CLASS_FLOATING_POINT:
            return 8 + 12           # head 8; bit offset 2, precision 2, exponent and mantissa fields 4, bias 4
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

    def _filters(self, position: int) -> list[Filter]:
        """The filter pipeline of a filter pipeline message (IV.A.2.l).

        Version 1: version 1, number of filters 1, reserved 6, then per filter
        the identifier 2, name length 2, flags 2, number of client values 2,
        the name padded to 8, the values (4 each) and 4 bytes of padding when
        their number is odd. Version 2: version 1, number of filters 1, then
        per filter the identifier 2, the name length 2 (only for identifiers
        of 256 and above), flags 2, number of client values 2, the name, the
        values.
        """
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
                filters.append(Filter(identifier=identifier, data=data))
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
                filters.append(Filter(identifier=identifier, data=data))
        else:
            raise ValueError("Unsupported filter pipeline message")
        return filters

    def _dataspace(self, position: int) -> tuple[int, ...]:
        """Shape of a version-1 dataspace message (IV.A.2.b).

        Fields: version 1, dimensionality 1, flags 1, reserved 5, then one
        dimension size L per dimension.
        """
        version = self.raw[position]
        rank = self.raw[position + 1]
        if version != 1:
            raise ValueError("Only version 1 dataspace messages are supported here")
        return tuple(self._length(position + 8 + index * self.length_size)
                     for index in range(rank))

    def _layout(self, position: int) -> Layout:
        """Storage of a dataset from a version-3 data layout message (IV.A.2.i).

        Fields: version 1, layout class 1, then by class

        * compact (0): data size 2, the data;
        * contiguous (1): address O, size L;
        * chunked (2): dimensionality 1 (the rank of the dataset + 1, the last
          dimension is the element size), address of the chunk B-tree O, the
          chunk dimensions (4 each).
        """
        version = self.raw[position]
        if version != 3:
            raise ValueError(f"Only version 3 data layout messages are supported here, got version {version}")
        kind = self.raw[position + 1]
        body = position + 2
        if kind == 0:
            size = _unpack(self.raw, body, 2)
            return Layout(storage="compact", address=body + 2, size=size)
        if kind == 1:
            return Layout(storage="contiguous", address=self._offset(body),
                          size=self._length(body + self.offset_size))
        if kind == 2:
            dimensionality = self.raw[body]
            address = self._offset(body + 1)
            chunk_dims = [_unpack(self.raw, body + 1 + self.offset_size + 4 * i, 4)
                          for i in range(dimensionality)]
            return Layout(storage="chunked", address=address, chunk_dims=chunk_dims)
        raise ValueError(f"Unsupported layout class {kind}")

    def _describe(self, header: ObjectHeader) -> DatasetDescription:
        """The shape, type, storage and filters from the messages of a dataset header (step 4)."""
        filters = (self._filters(header.one(MESSAGE_FILTERS).position)
                   if MESSAGE_FILTERS in header.messages else [])
        return DatasetDescription(shape=self._dataspace(header.one(MESSAGE_DATASPACE).position),
                                  dtype=self._datatype(header.one(MESSAGE_DATATYPE).position),
                                  layout=self._layout(header.one(MESSAGE_LAYOUT).position),
                                  filters=filters)

    # -- 5. data ------------------------------------------------------------

    @staticmethod
    def _undo_filters(payload, filters: list[Filter], itemsize: int, filter_mask: int = 0):
        """One chunk with its filters undone, the last applied first.

        A filter whose bit is set in ``filter_mask`` (bit 0: the first filter
        of the pipeline) was not applied to this chunk and is skipped.

        Example
        -------
        >>> packed = zlib.compress(bytes(range(8)))
        >>> list(File._undo_filters(packed, [Filter(FILTER_DEFLATE, [])], itemsize=1))
        [0, 1, 2, 3, 4, 5, 6, 7]
        >>> list(File._undo_filters(bytes(range(8)), [Filter(FILTER_DEFLATE, [])], itemsize=1, filter_mask=1))
        [0, 1, 2, 3, 4, 5, 6, 7]
        """
        for index in reversed(range(len(filters))):
            if (filter_mask >> index) & 1:
                continue
            identifier, data = filters[index]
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

    def _chunk_leaves(self, address: int | None, key_dimensionality: int) -> list[ChunkLeaf]:
        """Leaves of a chunk B-tree.

        Version-1 B-tree of node type 1 (III.A.1): the header of a group
        B-tree, then key, child O, key, child O, ..., key. A key: chunk size
        4, filter mask 4, then ``key_dimensionality`` offsets of 8 bytes: one
        per dimension of the dataset and one for the element dimension (the
        last, always 0).
        """
        if address is None:
            return []
        if bytes(self.raw[address:address + 4]) != b"TREE":
            raise ValueError("Chunk B-tree signature missing")
        if self.raw[address + 4] != 1:
            raise ValueError("Expected a raw-data chunk B-tree")
        level = self.raw[address + 5]
        used = _unpack(self.raw, address + 6, 2)
        position = address + 8 + 2 * self.offset_size
        key_size = 8 + 8 * key_dimensionality
        leaves = []
        for _ in range(used):
            size = _unpack(self.raw, position, 4)
            filter_mask = _unpack(self.raw, position + 4, 4)
            offsets = [_unpack(self.raw, position + 8 + 8 * i, 8) for i in range(key_dimensionality)]
            child = self._offset(position + key_size)
            leaves.append(ChunkLeaf(offsets=offsets, size=size, filter_mask=filter_mask, address=child))
            position += key_size + self.offset_size
        if level == 0:
            return leaves
        below = []
        for leaf in leaves:
            below.extend(self._chunk_leaves(leaf.address, key_dimensionality))
        return below

    def _read_mapped(self, description: DatasetDescription) -> np.ndarray:
        """Contiguous or compact data: a read-only view of the file (step 5)."""
        if description.filters:
            raise ValueError("A filtered contiguous dataset is not expected")
        shape = description.shape
        count = int(np.prod(shape)) if shape else 1
        block = np.frombuffer(self.data, dtype=description.dtype, count=count, offset=description.layout.address)
        return block.reshape(shape)

    def _read_chunked(self, description: DatasetDescription) -> np.ndarray:
        """Chunked data of one dimension: every chunk found by the B-tree, its filters undone (step 5)."""
        shape, dtype, layout = description.shape, description.dtype, description.layout
        if len(shape) != 1:
            raise ValueError("Only one-dimensional chunked datasets are supported here")
        count = shape[0]
        values = np.zeros(count, dtype=dtype)
        chunk = layout.chunk_dims[0]
        for leaf in self._chunk_leaves(layout.address, key_dimensionality=len(shape) + 1):
            start = leaf.offsets[0]
            length = min(chunk, count - start)
            if length <= 0:
                continue
            payload = memoryview(self.data)[leaf.address:leaf.address + leaf.size]
            if description.filters:
                payload = self._undo_filters(payload, description.filters, dtype.itemsize, leaf.filter_mask)
            values[start:start + length] = np.frombuffer(payload, dtype=dtype, count=length)
        return values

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

        Raises
        ------
        KeyError
            A name of the path is missing, or an inner name is not a group.
        ValueError
            The layout, filter or datatype is outside what the step files use.

        Example
        -------
        >>> import tempfile, h5py
        >>> directory = tempfile.TemporaryDirectory()
        >>> path = directory.name + "/steps.h5"
        >>> with h5py.File(path, "w", libver="earliest") as f:
        ...     _ = f.create_dataset("event_0/count", data=np.arange(4, dtype="<i4"))
        >>> steps = File(path)
        >>> steps.dataset("event_0/count").tolist()
        [0, 1, 2, 3]
        >>> steps.dataset("event_1/count")
        Traceback (most recent call last):
        KeyError: "event_1 not found; have ['event_0']"
        >>> del steps
        >>> directory.cleanup()
        """
        # 2. follow the path
        entry = self._entry_at(path)
        # 3. the header messages
        header = self._object_header(entry.header_address)
        # 4. shape, type, storage and filters
        description = self._describe(header)
        # 5. data
        if description.layout.storage in ("contiguous", "compact"):
            return self._read_mapped(description)
        return self._read_chunked(description).reshape(description.shape)

    def groups(self, path: str = "") -> list[str]:
        """Sorted names of the links in the group at ``path`` (the root by default).

        Parameters
        ----------
        path : str
            Slash-separated path of a group.

        Returns
        -------
        list of str

        Raises
        ------
        KeyError
            A name of the path is missing, or ``path`` is not a group.

        Example
        -------
        >>> import tempfile, h5py
        >>> directory = tempfile.TemporaryDirectory()
        >>> path = directory.name + "/steps.h5"
        >>> with h5py.File(path, "w", libver="earliest") as f:
        ...     _ = f.create_dataset("event_0/count", data=np.arange(4))
        ...     _ = f.create_dataset("event_0/energy", data=np.arange(3.0))
        >>> steps = File(path)
        >>> steps.groups(), steps.groups("event_0")
        (['event_0'], ['count', 'energy'])
        >>> del steps
        >>> directory.cleanup()
        """
        entry = self._entry_at(path)
        if not entry.is_group:
            raise KeyError(f"{path} is not a group")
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
    The example file is written with ``h5py``; the reader is the same
    whichever way the file is read:

    >>> import tempfile, h5py
    >>> directory = tempfile.TemporaryDirectory()
    >>> path = directory.name + "/steps.h5"
    >>> with h5py.File(path, "w") as f:
    ...     _ = f.create_dataset("event_0/count", data=np.arange(4))
    >>> read_dataset(path, "event_0/count").tolist()
    [0, 1, 2, 3]
    >>> read_dataset(path, "event_0/count").tolist() == File(path).dataset("event_0/count").tolist()
    True
    >>> directory.cleanup()
    """
    try:
        import h5py
    except ImportError:
        return File(path).dataset(dataset)
    with h5py.File(path, "r") as handle:
        return handle[dataset][...]
