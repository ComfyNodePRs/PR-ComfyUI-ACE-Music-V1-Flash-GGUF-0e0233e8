"""Small model-free checks for the audio.cpp GGUF metadata reader."""
import importlib.util
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest

# Reader tests do not need a running ComfyUI server.
comfy = types.ModuleType('comfy')
comfy.__path__ = []
comfy_sd = types.ModuleType('comfy.sd')
comfy.sd = comfy_sd
sys.modules.setdefault('comfy', comfy)
sys.modules.setdefault('comfy.sd', comfy_sd)
sys.modules.setdefault('folder_paths', types.ModuleType('folder_paths'))

module_path = Path(__file__).resolve().parents[1] / '__init__.py'
spec = importlib.util.spec_from_file_location('ace_music_gguf_reader_test', module_path)
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)


def u32(value): return struct.pack('<I', value)
def u64(value): return struct.pack('<Q', value)
def text(value):
    raw = value.encode('utf-8')
    return u64(len(raw)) + raw

def field(key, kind, value): return text(key) + u32(kind) + value

def array(kind, values):
    encoders = {0: lambda v: bytes([v]), 5: lambda v: struct.pack('<i', v),
                8: text, 10: u64, 11: lambda v: struct.pack('<q', v)}
    return u32(kind) + u64(len(values)) + b''.join(encoders[kind](v) for v in values)


def make_gguf(path, *, asset_end=3, logical_dims=(1, 2), tensor_type=1):
    fields = [
        field('general.architecture', 8, text('audiocpp')),
        field('audiocpp.model_spec.family', 8, text('ace_music')),
        field('audiocpp.tensor_names', 9, array(8, ['dit/silence_latents'])),
        field('audiocpp.tensor_ranks', 9, array(5, [len(logical_dims)])),
        field('audiocpp.tensor_shapes', 9, array(11, logical_dims)),
        field('audiocpp.embedded_files.names', 9, array(8, ['lm/tokenizer.json'])),
        field('audiocpp.embedded_files.offsets', 9, array(10, [0, asset_end])),
        field('audiocpp.embedded_files.data', 9, array(0, [97, 98, 99])),
    ]
    desc = text('dit/silence_latents') + u32(1) + u64(2) + u32(tensor_type) + u64(0)
    header = b'GGUF' + u32(3) + u64(1) + u64(len(fields)) + b''.join(fields) + desc
    header += b'\0' * ((-len(header)) % 32)
    Path(path).write_bytes(header + struct.pack('<ee', 1.0, 2.0))


class AudioCppReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, 'test.gguf')

    def tearDown(self):
        self.tmp.cleanup()

    def test_logical_shape_and_embedded_asset(self):
        make_gguf(self.path)
        reader = loader.AudioCppReader(self.path)
        tensor = reader.tensor('dit/silence_latents')
        self.assertEqual(list(tensor.shape), [1, 2])
        self.assertEqual(tensor.tolist(), [[1.0, 2.0]])
        self.assertEqual(bytes(reader.asset('lm/tokenizer.json').tolist()), b'abc')
        with self.assertRaisesRegex(ValueError, 'Missing embedded'):
            reader.asset('missing.json')

    def test_rejects_out_of_range_asset_offset(self):
        make_gguf(self.path, asset_end=4)
        with self.assertRaisesRegex(ValueError, 'Unsupported audio.cpp GGUF metadata'):
            loader.AudioCppReader(self.path)

    def test_rejects_logical_shape_size_mismatch(self):
        make_gguf(self.path, logical_dims=(1, 3))
        with self.assertRaisesRegex(ValueError, 'Logical/physical tensor size mismatch'):
            loader.AudioCppReader(self.path)

    def test_rejects_unsupported_tensor_type(self):
        make_gguf(self.path, tensor_type=2)
        reader = loader.AudioCppReader(self.path)
        with self.assertRaisesRegex(ValueError, 'Unsupported tensor type'):
            reader.tensor('dit/silence_latents')


if __name__ == '__main__':
    unittest.main()
