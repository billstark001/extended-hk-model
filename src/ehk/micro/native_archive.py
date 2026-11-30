"""Explicit diagnostic loader for ordinary-map native MessagePack/zstd archives.

Production statistics read SQLite. This loader deliberately has no JSON or
SQLite fallback and may materialize a large native response for an audit.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import msgpack
import zstandard


def load_native_archive(path_or_directory, expected_sha256=None):
    """Read one complete zstd frame containing one versioned response object."""
    path = Path(path_or_directory)
    if path.is_dir():
        path = path / 'native.msgpack.zst'
    digest = hashlib.sha256()
    decoder = zstandard.ZstdDecompressor().decompressobj()
    unpacker = msgpack.Unpacker(raw=False, strict_map_key=False, max_buffer_size=0)
    response = None
    found = False
    decoded_bytes = consumed = 0

    def feed(block):
        nonlocal response, found, decoded_bytes, consumed, unpacker
        decoded_bytes += len(block)
        if found or not block:
            return
        unpacker.feed(block)
        try:
            response = unpacker.unpack()
        except msgpack.OutOfData:
            return
        found = True
        consumed = unpacker.tell()
        unpacker = None  # Release its large input buffer before final checks.

    try:
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(64 * 1024), b''):
                digest.update(block)
                if decoder.eof:
                    raise ValueError('Native archive contains trailing compressed data')
                feed(decoder.decompress(block))
                if decoder.unused_data:
                    raise ValueError('Native archive contains trailing compressed data')
        feed(decoder.flush())
    except (msgpack.UnpackException, zstandard.ZstdError) as error:
        raise ValueError('Invalid native MessagePack/zstd archive') from error
    if not decoder.eof or not found:
        raise ValueError('Native archive is truncated or empty')
    if decoded_bytes != consumed:
        raise ValueError('Native archive must contain exactly one MessagePack object')
    if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
        raise ValueError('Native archive SHA-256 differs from its receipt')
    if not isinstance(response, dict) or type(response.get('version')) is not int or response['version'] != 1:
        raise ValueError('Native archive requires protocol version 1 response object')
    analysis = response.get('analysis')
    if not isinstance(analysis, dict) or type(analysis.get('definition_version')) is not int or analysis['definition_version'] != 2:
        raise ValueError('Native archive requires analysis definition version 2')
    if 'branch_ledger_version' in analysis and (type(analysis['branch_ledger_version']) is not int
                                               or analysis['branch_ledger_version'] not in (0, 1)):
        raise ValueError('Unsupported native archive branch ledger version')
    return response
