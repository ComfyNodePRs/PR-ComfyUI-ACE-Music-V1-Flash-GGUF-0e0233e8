"""Model-free checks for audio.cpp-style noise and window stitching."""
import sys
import types
import unittest
from unittest import mock

import torch
from test_gguf_reader import loader


class AudioCppSamplerTests(unittest.TestCase):
    def test_noise_is_deterministic_and_frame_major(self):
        noise = loader.audio_cpp_noise(42)
        self.assertEqual(noise.shape, (1, 128, 768))
        self.assertTrue(torch.equal(noise, loader.audio_cpp_noise(42)))
        # Independently checked against audio.cpp's C++ noise(768, 42).
        for frame, channel, expected in ((0, 0, -0.04468679), (0, 1, -0.44310874),
                                         (1, 0, -0.07198808), (767, 127, 0.62025118)):
            self.assertAlmostEqual(float(noise[0, channel, frame]), expected, delta=0.00003)
        self.assertFalse(torch.equal(noise, loader.audio_cpp_noise(43)))

    def test_windows_preserve_overlap_and_slice_codes(self):
        calls = []

        def fake_sample(model, noise, cfg, sampler, sigmas, positive, negative,
                        reference, noise_mask=None, callback=None, seed=None):
            calls.append((positive[0][1]['audio_codes'].clone(), reference.clone(), noise_mask, sigmas.clone()))
            callback(0, None, None, 1)
            return torch.full_like(reference, float(len(calls)))

        sample = types.ModuleType('comfy.sample')
        sample.sample_custom = fake_sample
        samplers = types.ModuleType('comfy.samplers')
        samplers.sampler_object = lambda x: x
        utils = types.ModuleType('comfy.utils')
        utils.ProgressBar = lambda total: types.SimpleNamespace(update_absolute=lambda value: None)
        modules = {'comfy.sample': sample, 'comfy.samplers': samplers, 'comfy.utils': utils}
        attrs = {'sample': sample, 'samplers': samplers, 'utils': utils}
        codes = torch.arange(900).reshape(1, -1)
        latent = {'samples': torch.zeros((1, 128, 900)), 'type': 'audio'}
        with mock.patch.dict(sys.modules, modules), mock.patch.multiple(sys.modules['comfy'], create=True, **attrs):
            result, = loader.AceMusicAudioCppSampler().sample(None, [[None, {'audio_codes': codes}]], latent, 42, 1, 'ab3')
        self.assertEqual([x[0].shape[-1] for x in calls], [768, 388])
        self.assertEqual(int(calls[1][0][0, 0]), 512)
        self.assertTrue(torch.all(calls[1][2][:, :, :240] == 0))
        self.assertEqual(result['samples'].shape[-1], 900)
        self.assertEqual(float(result['samples'][0, 0, 752]), 1.0)
        self.assertEqual(float(result['samples'][0, 0, 767]), 2.0)
        self.assertTrue(torch.equal(calls[0][3], torch.tensor([1.0, 0.0])))
        self.assertEqual([start for start, _ in result['ace_music_audio_cpp_windows']], [0, 512])

    def test_vae_crossfades_window_audio_and_keeps_level(self):
        class FakeVAE:
            audio_sample_rate = 48000
            upscale_ratio = 1920

            def decode(self, window):
                return torch.full((1, window.shape[-1] * 1920, 2), float(window[0, 0, 0]))

        merged = torch.zeros((1, 128, 900))
        windows = [(0, torch.ones((1, 128, 768))), (512, torch.full((1, 128, 388), 2.0))]
        data = {'samples': merged, 'ace_music_audio_cpp_windows': windows,
                'ace_music_audio_cpp_source': merged}
        audio, = loader.AceMusicVAEDecode().decode(data, FakeVAE())
        waveform = audio['waveform']
        self.assertEqual(tuple(waveform.shape), (1, 2, 900 * 1920))
        self.assertEqual(audio['sample_rate'], 48000)
        self.assertEqual(float(waveform[0, 0, 512 * 1920]), 1.0)
        self.assertEqual(float(waveform[0, 0, 768 * 1920 - 1]), 2.0)
        self.assertAlmostEqual(float(waveform[0, 0, 640 * 1920]), 1.5, places=4)
        data['samples'] = merged.clone()
        with self.assertRaisesRegex(ValueError, 'unmodified'):
            loader.AceMusicVAEDecode().decode(data, FakeVAE())


if __name__ == '__main__':
    unittest.main()
