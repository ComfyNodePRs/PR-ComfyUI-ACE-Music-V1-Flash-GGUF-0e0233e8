"""Load the audio.cpp F16 ACE Music bundle as native Comfy MODEL/CLIP/VAE.

The bundle is specific to audio.cpp's F16 pack, not a generic GGUF loader.
Decoder transposed-convolution kernels are unpacked from its phase-packed form.
Tokenizer assets, logical shapes, and model weights come from the GGUF.
An included shape manifest validates compatibility with the native nodes.
"""
import json
import logging
import math
import mmap
import os
import struct

import torch
import comfy.sd
import folder_paths

GGUF_NAME = 'ACE-Music/audio-cpp/ace-music-v1-flash-f16.gguf'
SCHEMA_PATH = os.path.join(os.path.dirname(__file__), 'ace_music_flash_schema.json')

class AudioCppReader:
    def __init__(self, path):
        with open(path, 'rb') as source:
            self.buf = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY)
        self.pos = 0
        if self.take(4) != b'GGUF' or self.u32() != 3:
            raise ValueError('Expected a GGUF v3 file')
        count, field_count = self.u64(), self.u64()
        if count > 10000 or field_count > 10000:
            raise ValueError('Unexpected GGUF header size')
        names = ranks = shapes = asset_names = asset_offsets = asset_data = None
        architecture = family = None
        alignment = 32
        for _ in range(field_count):
            key = self.string(); t = self.u32()
            if key == 'audiocpp.tensor_names' and t == 9:
                item_type, n = self.u32(), self.u64()
                if item_type != 8 or n != count:
                    raise ValueError('Invalid audio.cpp logical names')
                names = [self.string() for _ in range(n)]
            elif key in ('general.architecture', 'audiocpp.model_spec.family') and t == 8:
                value = self.string()
                if key == 'general.architecture': architecture = value
                else: family = value
            elif key in ('audiocpp.tensor_ranks', 'audiocpp.tensor_shapes',
                         'audiocpp.embedded_files.offsets') and t == 9:
                item_type, n = self.u32(), self.u64()
                formats = {'audiocpp.tensor_ranks': (5, '<i', 8 * count),
                           'audiocpp.tensor_shapes': (11, '<q', 8 * count),
                           'audiocpp.embedded_files.offsets': (10, '<Q', 10001)}
                expected_type, fmt, limit = formats[key]
                if item_type != expected_type or n > limit:
                    raise ValueError(f'Invalid GGUF metadata array: {key}')
                values = [struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0] for _ in range(n)]
                if key == 'audiocpp.tensor_ranks': ranks = values
                elif key == 'audiocpp.tensor_shapes': shapes = values
                else: asset_offsets = values
            elif key == 'audiocpp.embedded_files.names' and t == 9:
                item_type, n = self.u32(), self.u64()
                if item_type != 8 or n > 10000: raise ValueError('Invalid embedded file names')
                asset_names = [self.string() for _ in range(n)]
            elif key == 'audiocpp.embedded_files.data' and t == 9:
                item_type, n = self.u32(), self.u64()
                if item_type != 0 or self.pos + n > len(self.buf):
                    raise ValueError('Invalid embedded file data')
                asset_data = (self.pos, n)
                self.pos += n
            elif key == 'general.alignment' and t == 4:
                alignment = self.u32()
            else:
                self.skip(t)
        if (architecture != 'audiocpp' or family != 'ace_music' or names is None
                or ranks is None or shapes is None or len(ranks) != count
                or any(rank < 0 or rank > 8 for rank in ranks) or sum(ranks) != len(shapes)
                or asset_names is None or asset_offsets is None or asset_data is None
                or len(asset_offsets) != len(asset_names) + 1
                or len(set(asset_names)) != len(asset_names)
                or asset_offsets[0] != 0 or asset_offsets[-1] > asset_data[1]
                or any(a > b for a, b in zip(asset_offsets, asset_offsets[1:]))
                or not (1 <= alignment <= 4096 and alignment & (alignment-1) == 0)):
            raise ValueError('Unsupported audio.cpp GGUF metadata')
        infos = []
        for _ in range(count):
            physical = self.string(); dims = self.u32()
            if dims > 8: raise ValueError('Invalid tensor dimensions')
            shape = [self.u64() for _ in range(dims)]
            typ, offset = self.u32(), self.u64()
            infos.append((physical, list(reversed(shape)), typ, offset))
        self.data_start = (self.pos + alignment - 1) // alignment * alignment
        self.infos = dict(zip(names, infos))
        if len(self.infos) != count: raise ValueError('Duplicate logical tensor names')
        self.logical_shapes = {}
        cursor = 0
        for name, rank in zip(names, ranks):
            shape = shapes[cursor:cursor+rank]
            cursor += rank
            if any(dim <= 0 for dim in shape): raise ValueError(f'Invalid logical shape: {name}')
            physical_shape = self.infos[name][1]
            if math.prod(shape) != math.prod(physical_shape):
                raise ValueError(f'Logical/physical tensor size mismatch: {name}')
            self.logical_shapes[name] = shape
        self.assets = {name: (asset_data[0] + asset_offsets[i], asset_offsets[i+1] - asset_offsets[i])
                       for i, name in enumerate(asset_names)}

    def take(self,n):
        if n < 0 or self.pos+n > len(self.buf): raise ValueError('Truncated GGUF')
        x=self.buf[self.pos:self.pos+n]; self.pos+=n; return x
    def u32(self): return struct.unpack('<I',self.take(4))[0]
    def u64(self): return struct.unpack('<Q',self.take(8))[0]
    def string(self): return self.take(self.u64()).decode('utf-8')
    def skip(self,t):
        sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
        if t in sizes:self.take(sizes[t]);return
        if t==8:self.take(self.u64());return
        if t==9:
            it,n=self.u32(),self.u64()
            if it in sizes:
                size=sizes[it]*n
                if self.pos+size>len(self.buf):raise ValueError('Truncated GGUF array')
                self.pos+=size
            elif it==8:
                for _ in range(n):self.take(self.u64())
            else:raise ValueError('Unsupported GGUF metadata array')
            return
        raise ValueError('Unsupported GGUF metadata type')
    def tensor(self,name):
        _,shape,typ,offset=self.infos[name]
        dtypes={0:torch.float32,1:torch.float16,30:torch.bfloat16}
        if typ not in dtypes:raise ValueError(f'Unsupported tensor type {typ}: {name}; F16 package required')
        n=math.prod(shape) if shape else 1
        return torch.frombuffer(self.buf,dtype=dtypes[typ],count=n,offset=self.data_start+offset).reshape(self.logical_shapes[name])
    def asset(self, name):
        if name not in self.assets: raise ValueError(f'Missing embedded GGUF asset: {name}')
        offset, length = self.assets[name]
        if not 0 < length <= 64 * 1024 * 1024: raise ValueError(f'Invalid embedded GGUF asset size: {name}')
        return torch.frombuffer(self.buf, dtype=torch.uint8, count=length, offset=offset).clone()

def target(name):
    if name.startswith('lm/model.language_model.'):
        return 'text_encoders.lm.'+name[len('lm/model.language_model.'):]
    if name.startswith('loop/'):
        k=name[len('loop/'):]
        return 'text_encoders.lm.'+('initial_state.weight' if k=='initial_state' else k)
    if name=='dit/silence_latents':return 'model.diffusion_model.silence_latents'
    if name.startswith('dit/model.'):
        k=name[len('dit/model.'):].removeprefix('transformer.')
        k=k.replace('embeddings.ace_music_token_embed','embeddings.hk_music_token_embed').replace('embeddings.ace_music_token_proj','embeddings.hk_music_token_pair_proj')
        return 'model.diffusion_model.'+k
    for enc in ('prompt_encoder','lyrics_encoder'):
        pref='dit/'+enc+'.'
        if name.startswith(pref):return 'text_encoders.'+enc+'.'+name[len(pref):]
    return None

def taps(stride):
    if stride == 1:return [(0,(2,1,0))]
    pad=stride//2
    return [((phase+pad)%stride,(phase+pad+stride,phase+pad) if phase<pad else (phase+pad,phase+pad-stride)) for phase in range(stride)]

def decoder_state(reader):
    out={}
    for kind in ('act','act2'):
        for par in ('alpha','inverse_beta'):
            out[f'vae.bottleneck_block.{kind}.{par}']=reader.tensor(f'decoder/bottleneck.{kind}.{par}')
    for kind in ('conv1','conv2','shortcut'):
        for par in ('weight','bias'):
            v=reader.tensor(f'decoder/bottleneck.{kind}.{par}')
            out[f'vae.bottleneck_block.{kind}.{par}']=v.unsqueeze(-1) if par=='weight' else v
    blocks=[('pre_split_block',(1,1))]+[(f'decoder_stream.{i}',s) for i,s in enumerate(((2,2),(2,2),(1,2),(1,2),(1,4),(1,2),(1,2)))]
    for i,(prefix,(st,sf)) in enumerate(blocks):
        base=f'decoder/block.{i}.'; dst='vae.'+prefix+'.'
        for par in ('alpha','inverse_beta'):out[dst+'act.'+par]=reader.tensor(base+par)
        out[dst+'conv1.weight']=reader.tensor(base+'conv1.weight')
        out[dst+'conv1.bias']=reader.tensor(base+'conv1.bias')
        out[dst+'projection.weight']=reader.tensor(base+'shortcut.weight')
        fused=reader.tensor(base+'bias')
        out[dst+'projection.bias']=torch.zeros_like(fused)
        out[dst+'transposed_conv.bias']=fused
        packed=reader.tensor(base+'upsample.weight')
        cout=packed.shape[0]//(st*sf); cin=packed.shape[1]
        kt=max(3,2*st);kf=max(3,2*sf)
        restored=torch.empty((cin,cout,kt,kf),dtype=packed.dtype)
        for tslot,ttaps in taps(st):
            for fslot,ftaps in taps(sf):
                rows=slice(fslot+sf*tslot,None,st*sf)
                for t,ti in enumerate(ttaps):
                    for f,fi in enumerate(ftaps):
                        restored[:,:,ti,fi]=packed[rows,:,t,f].transpose(0,1)
        out[dst+'transposed_conv.weight']=restored
    out['vae.output_conv.weight']=reader.tensor('decoder/output.weight')
    out['vae.output_conv.bias']=reader.tensor('decoder/output.bias')
    return out

class AceMusicNativeGGUF:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'gguf_name':([GGUF_NAME],)}}
    RETURN_TYPES=('MODEL','CLIP','VAE')
    FUNCTION='load'
    CATEGORY='audio/ACE Music audio.cpp'
    DESCRIPTION='Experimental: audio.cpp F16 GGUF weights and embedded tokenizer assets exposed to native ACE Music MODEL / CLIP / VAE nodes.'
    def load(self,gguf_name):
        gguf_path=folder_paths.get_full_path('audio_encoders',gguf_name)
        if not gguf_path:raise FileNotFoundError('ACE Music F16 GGUF is required')
        with open(SCHEMA_PATH, encoding='utf-8') as f:
            expected=json.load(f)
        reader=AudioCppReader(gguf_path)
        state={}
        for name in reader.infos:
            key=target(name)
            if key:
                if key not in expected:raise ValueError(f'Unexpected mapped tensor {key}')
                v=reader.tensor(name)
                shape=expected[key]
                if list(v.shape)!=shape:
                    if not (key.endswith('.refiner_scale') and list(v.shape)==[1] and shape==[]):
                        raise ValueError(f'Shape mismatch {key}: {tuple(v.shape)} vs {shape}')
                    v=v.reshape(shape)
                state[key]=v
        state.update(decoder_state(reader))
        for key, name in (('text_encoders.ace_lm_tokenizer_json', 'lm/tokenizer.json'),
                          ('text_encoders.ace_dit_tokenizer_json', 'dit/tokenizer/tokenizer.json')):
            state[key]=reader.asset(name)
        missing=set(expected)-set(state);extra=set(state)-set(expected)
        wrong=[(k,list(state[k].shape),shape) for k,shape in expected.items() if k in state and list(state[k].shape)!=shape]
        if missing or extra or wrong:raise ValueError(f'GGUF architecture mismatch: missing={sorted(missing)}, extra={sorted(extra)}, shapes={wrong[:10]}')
        logging.info('[ACE Music native GGUF] loading %d package tensors and embedded tokenizer assets',len(reader.infos))
        result=comfy.sd.load_state_dict_guess_config(state,output_vae=True,output_clip=True,output_clipvision=False,embedding_directory=folder_paths.get_folder_paths('embeddings'))
        if not result or any(x is None for x in result[:3]):raise RuntimeError('Failed to create native ACE Music MODEL / CLIP / VAE')
        return tuple(result[:3])


class GX10AceMusicNativeGGUF(AceMusicNativeGGUF):
    """Compatibility alias for workflows created with the original node ID."""
    DEPRECATED = True


def audio_cpp_noise(seed, frames=768):
    """Threefry2x32 noise, in audio.cpp's frame-major ordering."""
    half = frames * 128 // 2
    mask = 0xffffffff
    high = (seed >> 32) & mask
    low = seed & mask
    keys = (high, low, high ^ low ^ 0x1bd11bda)
    left = (torch.arange(half, dtype=torch.int64) + high) & mask
    right = (torch.arange(half, dtype=torch.int64) + half + low) & mask
    rotations = ((13, 15, 26, 6), (17, 29, 16, 24))
    for block in range(5):
        for shift in rotations[block % 2]:
            left = (left + right) & mask
            right = left ^ (((right << shift) | (right >> (32 - shift))) & mask)
        left = (left + keys[(block + 1) % 3]) & mask
        right = (right + keys[(block + 2) % 3] + block + 1) & mask
    upper = torch.nextafter(torch.tensor(1.0), torch.tensor(0.0))
    uniform = torch.cat((left, right)).to(torch.float32) * (2.0 ** -32)
    uniform = torch.minimum(uniform, upper) * 2.0 - upper
    return (torch.erfinv(uniform) * math.sqrt(2.0)).reshape(frames, 128).transpose(0, 1).unsqueeze(0).contiguous()


class AceMusicAudioCppSampler:
    """ACE Music windowed sampler using audio.cpp's noise and schedule."""
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'model': ('MODEL',), 'positive': ('CONDITIONING',),
            'latent_image': ('LATENT',),
            'seed': ('INT', {'default': 42, 'min': 0, 'max': 0xffffffff}),
            'steps': ('INT', {'default': 15, 'min': 1, 'max': 1000}),
            'sampler': (['ab3', 'euler'],),
        }}

    RETURN_TYPES = ('LATENT',)
    FUNCTION = 'sample'
    CATEGORY = 'audio/ACE Music audio.cpp'
    DESCRIPTION = 'ACE Music audio.cpp-style Threefry noise, uniform flow schedule and overlapping windows. Native ComfyUI model and VAE still apply.'

    def sample(self, model, positive, latent_image, seed, steps, sampler):
        import comfy.sample
        import comfy.samplers
        import comfy.utils
        latent = latent_image['samples']
        if latent.ndim != 3 or latent.shape[0] != 1 or latent.shape[1] != 128:
            raise ValueError('ACE Music audio.cpp sampler requires a single [1, 128, frames] latent')
        if torch.count_nonzero(latent).item() or 'noise_mask' in latent_image:
            raise ValueError('ACE Music audio.cpp sampler requires an empty latent without a noise mask')
        frames = latent.shape[-1]
        if any('audio_codes' not in c[1] or c[1]['audio_codes'].shape[-1] != frames for c in positive):
            raise ValueError('ACE Music conditioning audio codes must match the latent length')
        noise = audio_cpp_noise(seed)
        sigmas = torch.tensor([1.0 - i / steps for i in range(steps + 1)], dtype=torch.float32)
        retained = None
        windows = []
        progress = comfy.utils.ProgressBar(((max(0, frames - 768) + 511) // 512 + 1) * steps)
        completed = 0
        while retained is None or retained.shape[-1] < frames:
            previous = 0 if retained is None else retained.shape[-1]
            overlap = min(previous, 256)
            start = previous - overlap
            end = min(frames, start + 768)
            length = end - start
            redo = min(overlap, 16)
            locked = overlap - redo
            reference = torch.zeros((1, 128, length), dtype=torch.float32)
            if overlap:
                reference[:, :, :overlap] = retained[:, :, start:previous]
            mask = None
            if locked:
                mask = torch.ones((1, 1, length), dtype=torch.float32)
                mask[:, :, :locked] = 0
            condition = []
            for embedding, metadata in positive:
                metadata = metadata.copy()
                metadata['audio_codes'] = metadata['audio_codes'][..., start:end]
                condition.append([embedding, metadata])
            def callback(step, x0, x, total):
                progress.update_absolute(completed + step + 1)
            result = comfy.sample.sample_custom(model, noise[:, :, :length], 1.0,
                comfy.samplers.sampler_object(sampler), sigmas, condition, [], reference,
                noise_mask=mask, callback=callback, seed=seed)
            result = result.cpu().float()
            if locked:
                result[:, :, :locked] = reference[:, :, :locked]
            if redo:
                blend = torch.linspace(0, 1, redo) if redo > 1 else torch.zeros(1)
                result[:, :, locked:overlap] = torch.lerp(reference[:, :, locked:overlap], result[:, :, locked:overlap], blend)
            windows.append((start, result))
            retained = result if retained is None else torch.cat((retained[:, :, :start], result), dim=-1)
            completed += steps
        output = latent_image.copy()
        output['samples'] = retained
        output['ace_music_audio_cpp_windows'] = windows
        output['ace_music_audio_cpp_source'] = retained
        return (output,)


class AceMusicVAEDecode:
    """Decode native ACE VAE windows and crossfade like the audio.cpp session."""
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'samples': ('LATENT',), 'vae': ('VAE',)}}

    RETURN_TYPES = ('AUDIO',)
    FUNCTION = 'decode'
    CATEGORY = 'audio/ACE Music audio.cpp'
    DESCRIPTION = 'Native ACE VAE with audio.cpp-style window crossfades and no automatic loudness normalization. Requires ACE Music Sampler windows.'

    def decode(self, samples, vae):
        latent = samples['samples']
        if latent.ndim != 3 or latent.shape[0] != 1 or latent.shape[1] != 128:
            raise ValueError('ACE Music VAE Decode requires a single [1, 128, frames] latent')
        if getattr(vae, 'audio_sample_rate', None) != 48000 or getattr(vae, 'upscale_ratio', None) != 1920:
            raise ValueError('ACE Music VAE Decode requires the ACE Music 48 kHz VAE')
        windows = samples.get('ace_music_audio_cpp_windows')
        if not windows or samples.get('ace_music_audio_cpp_source') is not latent:
            raise ValueError('Connect an unmodified output from ACE Music Sampler (audio.cpp style)')
        pieces = []
        pending = None
        committed = 0
        total_frames = latent.shape[-1]
        for index, (start, window) in enumerate(windows):
            final = index == len(windows) - 1
            end = start + window.shape[-1]
            if window.ndim != 3 or window.shape[:2] != (1, 128) or start < 0 or end > total_frames:
                raise ValueError('Invalid ACE Music sampler window')
            if start * 1920 != committed or (not final and end - start != 768) or (final and end != total_frames):
                raise ValueError('Inconsistent ACE Music sampler window positions')
            audio = vae.decode(window).movedim(-1, 1).float()
            if audio.shape != (1, 2, window.shape[-1] * 1920):
                raise ValueError('Unexpected ACE Music VAE decoded audio shape')
            if pending is not None:
                fade = pending.shape[-1]
                if fade > audio.shape[-1]:
                    raise ValueError('ACE Music crossfade exceeds decoded window')
                weights = torch.linspace(0, 1, fade, device=audio.device, dtype=audio.dtype) if fade > 1 else audio.new_zeros(1)
                audio[:, :, :fade] = torch.lerp(pending.to(audio.device), audio[:, :, :fade], weights)
            stable_frames = end if final else end - 256
            count = (stable_frames - start) * 1920
            pieces.append(audio[:, :, :count])
            pending = audio[:, :, count:]
            committed = stable_frames * 1920
        waveform = torch.cat(pieces, dim=-1)
        if waveform.shape[-1] != total_frames * 1920:
            raise ValueError('ACE Music decoded audio length mismatch')
        return ({'waveform': waveform, 'sample_rate': 48000},)


NODE_CLASS_MAPPINGS={'AceMusicNativeGGUF':AceMusicNativeGGUF,
                     'GX10AceMusicNativeGGUF':GX10AceMusicNativeGGUF,
                     'AceMusicAudioCppSampler':AceMusicAudioCppSampler,
                     'AceMusicVAEDecode':AceMusicVAEDecode}
NODE_DISPLAY_NAME_MAPPINGS={'AceMusicNativeGGUF':'ACE Music Flash F16 GGUF → MODEL / CLIP / VAE (Experimental)',
                            'GX10AceMusicNativeGGUF':'ACE Music Flash F16 GGUF → MODEL / CLIP / VAE (Legacy)',
                            'AceMusicAudioCppSampler':'ACE Music Sampler (audio.cpp style)',
                            'AceMusicVAEDecode':'ACE Music VAE Decode (audio.cpp style)'}
