import hashlib
from pathlib import Path
import tempfile
import unittest

import msgpack
import zstandard

from ehk.micro.native_archive import load_native_archive


class NativeArchiveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)/'native.msgpack.zst'
        self.response = dict(version=1,analysis=dict(definition_version=2,branch_ledger_version=1),
                             results=[],large_integer=1800000000000000001)

    def write(self, value, trailing=b''):
        self.path.write_bytes(zstandard.ZstdCompressor().compress(msgpack.packb(value,use_bin_type=True)+trailing))

    def test_standalone_and_directory_with_exact_hash(self):
        self.write(self.response)
        digest=hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.assertEqual(load_native_archive(self.path,digest),self.response)
        self.assertEqual(load_native_archive(self.path.parent),self.response)
        with self.assertRaisesRegex(ValueError,'SHA-256'):
            load_native_archive(self.path,'0'*64)

    def test_extra_objects_partial_trailing_data_and_truncation(self):
        for trailing in (msgpack.packb({}),b'\x92'):
            self.write(self.response,trailing)
            with self.subTest(trailing=trailing),self.assertRaisesRegex(ValueError,'exactly one'):
                load_native_archive(self.path)
        self.write(self.response)
        data=self.path.read_bytes()
        self.path.write_bytes(data[:-1])
        with self.assertRaises(ValueError):load_native_archive(self.path)
        self.path.write_bytes(data+zstandard.ZstdCompressor().compress(b''))
        with self.assertRaisesRegex(ValueError,'trailing compressed'):
            load_native_archive(self.path)

    def test_versions_and_no_implicit_json_fallback(self):
        for value in ([],dict(self.response,version=2),dict(self.response,version=True),
                      dict(self.response,analysis={'definition_version':3}),
                      dict(self.response,analysis={'definition_version':2,'branch_ledger_version':2})):
            self.write(value)
            with self.subTest(value=value),self.assertRaises(ValueError):load_native_archive(self.path)
        self.path.unlink()
        self.path.with_name('native.json').write_text('{}')
        with self.assertRaises(FileNotFoundError):load_native_archive(self.path.parent)


if __name__=='__main__':unittest.main()
