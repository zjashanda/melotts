#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, subprocess, time, wave
from pathlib import Path
import soundfile as sf

from melo.api import TTS


def read_lines(path: Path, limit: int):
    out=[]
    for raw in path.read_text(encoding='utf-8').splitlines():
        t=raw.strip()
        if t:
            out.append(t)
            if len(out)>=limit: break
    return out


def add_punc(t: str) -> str:
    return t if t[-1:] in '。？！,.!?，、；;' else t + '。'


def convert_16k_mono_s16(src: Path, dst: Path):
    subprocess.run([
        'ffmpeg','-y','-hide_banner','-loglevel','error',
        '-i',str(src),'-ar','16000','-ac','1','-sample_fmt','s16',str(dst)
    ], check=True)


def verify_wav(path: Path):
    with wave.open(str(path),'rb') as w:
        return {'sample_rate': w.getframerate(), 'channels': w.getnchannels(), 'sample_width': w.getsampwidth(), 'frames': w.getnframes(), 'duration': w.getnframes()/w.getframerate()}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--text', default='aoke.txt')
    ap.add_argument('--lines', type=int, default=10)
    ap.add_argument('--out-dir', default='bstemp/melo_tts_aoke_zh')
    ap.add_argument('--language', default='ZH')
    ap.add_argument('--speaker', default='')
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--noise-scale', type=float, default=0.45)
    ap.add_argument('--noise-scale-w', type=float, default=0.6)
    ap.add_argument('--sdp-ratio', type=float, default=0.2)
    ap.add_argument('--use-bert', action='store_true')
    ap.add_argument('--zh-mix-en', action='store_true', help='Use MeloTTS mixed Chinese/English frontend for ZH instead of pure Chinese.')
    args=ap.parse_args()
    out=Path(args.out_dir); raw_dir=out/'_raw'; out.mkdir(parents=True,exist_ok=True); raw_dir.mkdir(parents=True,exist_ok=True)
    stats={'engine':'MeloTTS','language':args.language,'target_audio':{'sample_rate':16000,'channels':1,'sample_width':2},'items':[],'started_at':time.strftime('%Y-%m-%d %H:%M:%S')}
    t0=time.perf_counter()
    model=TTS(language=args.language, device='cpu', use_hf=True)
    if args.language == 'ZH' and not args.zh_mix_en:
        # The upstream ZH loader switches to ZH_MIX_EN, which imports English
        # and Japanese frontends. For pure Mandarin command words, ZH is faster
        # and avoids unrelated dependencies.
        model.language = 'ZH'
    if not args.use_bert:
        model.hps.data.disable_bert=True
    load_sec=time.perf_counter()-t0
    stats['load_sec']=load_sec
    spk2id=dict(model.hps.data.spk2id)
    stats['spk2id']=spk2id
    if args.speaker:
        speaker_id=spk2id[args.speaker]
        speaker_name=args.speaker
    else:
        speaker_name=next(iter(spk2id))
        speaker_id=spk2id[speaker_name]
    stats['speaker_name']=speaker_name; stats['speaker_id']=int(speaker_id); stats['source_sample_rate']=int(model.hps.data.sampling_rate); stats['use_bert']=bool(args.use_bert)
    print('loaded', load_sec, 'source_sr', model.hps.data.sampling_rate, 'speaker', speaker_name, speaker_id, 'disable_bert', getattr(model.hps.data,'disable_bert',None), flush=True)
    total_wall=0; total_audio=0
    for i,text in enumerate(read_lines(Path(args.text), args.lines),1):
        tts_text=add_punc(text)
        raw=raw_dir/f'{i:03d}.wav'; dst=out/f'{i:03d}.wav'; mp3=out/f'{i:03d}.mp3'
        print(f'[{i}/{args.lines}] {tts_text}', flush=True)
        st=time.perf_counter()
        audio=model.tts_to_file(tts_text, speaker_id, output_path=None, sdp_ratio=args.sdp_ratio, noise_scale=args.noise_scale, noise_scale_w=args.noise_scale_w, speed=args.speed, quiet=True)
        sf.write(str(raw), audio, int(model.hps.data.sampling_rate), subtype='PCM_16')
        convert_16k_mono_s16(raw,dst)
        subprocess.run(['ffmpeg','-y','-hide_banner','-loglevel','error','-i',str(dst),'-codec:a','libmp3lame','-b:a','128k',str(mp3)], check=True)
        wall=time.perf_counter()-st
        info=verify_wav(dst)
        total_wall+=wall; total_audio+=info['duration']
        item={'index':i,'input_text':text,'tts_text':tts_text,'wav':str(dst),'mp3':str(mp3),'raw_wav':str(raw),'synth_sec':wall,**info,'rtf':wall/info['duration'] if info['duration'] else None}
        stats['items'].append(item)
        stats['total_synth_sec']=total_wall; stats['total_audio_sec']=total_audio; stats['avg_rtf']=total_wall/total_audio if total_audio else None
        (out/'stats.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'[{i}] done wall={wall:.2f}s audio={info["duration"]:.2f}s rtf={item["rtf"]:.2f} wav={dst}', flush=True)
    stats['finished_at']=time.strftime('%Y-%m-%d %H:%M:%S')
    (out/'stats.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:stats[k] for k in ['load_sec','total_synth_sec','total_audio_sec','avg_rtf']},ensure_ascii=False,indent=2), flush=True)

if __name__=='__main__': main()
