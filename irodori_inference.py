import json
import os
import torch
import numpy as np
from pathlib import Path
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
)
from huggingface_hub import hf_hub_download

# ---------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------
MODEL_REPO = "Aratako/Irodori-TTS-600M-v3-VoiceDesign"
CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"
OUTPUT_DIR = "output_dataset"
JSON_DIR = "."  # JSONファイルがあるディレクトリ

# 合成パラメータ（必要に応じて調整）
NUM_STEPS = 40
SEED = 42
DURATION_SCALE = 1.0

# ---------------------------------------------------------------------------
# モデル読み込み
# ---------------------------------------------------------------------------
def load_runtime():
    print(f"[Info] Downloading checkpoint from {MODEL_REPO}...")
    checkpoint_path = hf_hub_download(repo_id=MODEL_REPO, filename="model.safetensors")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = "bf16" if device == "cuda" else "fp32"
    
    key = RuntimeKey(
        checkpoint=checkpoint_path,
        model_device=device,
        codec_repo=CODEC_REPO,
        model_precision=precision,
        codec_device=device,
        codec_precision=precision,
    )
    
    print("[Info] Building runtime...")
    runtime = InferenceRuntime.from_key(key)
    print("[Info] Model loaded successfully.")
    return runtime

# ---------------------------------------------------------------------------
# 音声合成関数
# ---------------------------------------------------------------------------
def synthesize_text(runtime, text, caption=None, seed=SEED):
    """
    テキストから音声を合成し、numpy配列とサンプリングレートを返す。
    """
    request = SamplingRequest(
        text=text,
        caption="若く元気な女性の声。近い距離感で、明るくやわらかく自然に話している。",
        ref_wav=None,       # 参考音声なし（ゼロショット/ベースモデル使用）
        no_ref=True,
        num_candidates=1,
        decode_mode="sequential",
        duration_scale=DURATION_SCALE,
        num_steps=NUM_STEPS,
        seed=seed,
        cfg_guidance_mode="independent",
        cfg_scale_text=3.0,
        cfg_scale_caption=4.0,
        cfg_scale_speaker=0.0, # ref_wavがないため0
        trim_tail=True,
    )
    
    result = runtime.synthesize(request)
    if len(result.audios) == 0:
        raise ValueError("Synthesis failed: no audio generated.")
    
    # 最初の候補を取得
    audio_tensor = result.audios[0]
    sample_rate = result.sample_rate
    
    # Tensor -> Numpy (float32, shape: [1, T] -> [T])
    waveform = audio_tensor.squeeze(0).float().numpy()
    return waveform, sample_rate

# ---------------------------------------------------------------------------
# メイン処理
# ---------------------------------------------------------------------------
def main():
    # 出力ディレクトリ作成
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "audio"), exist_ok=True)
    
    # ランタイム初期化
    runtime = load_runtime()
    
    # 結果保存用リスト
    dataset_records = []
    
    # 1. toxic_clean_pairs_0.json の処理
    #    ペア: (original_toxic, cleaned_nyan)
    #    目的: 毒性のある発話から、クリーンな発話への変換学習用
    print("\n[Process] Processing toxic_clean_pairs_0.json...")
    try:
        with open(os.path.join(JSON_DIR, "toxic_clean_pairs_0.json"), "r", encoding="utf-8") as f:
            toxic_data = json.load(f)
        
        for idx, item in enumerate(toxic_data):
            original_text = item.get("original_toxic", "")
            cleaned_text = item.get("cleaned_nyan", "")
            
            if not original_text or not cleaned_text:
                continue
                
            print(f"  Synthesizing pair {idx+1}: '{original_text}' -> '{cleaned_text}'")
            
            # 入力音声（Original）を合成
            # ※ Audio-to-Audio の入力として、元の毒性文の音声が必要になる場合が多い
            #   ここでは「Originalの音声」を生成して保存する
            wav_orig, sr = synthesize_text(runtime, original_text, seed=SEED + idx)
            file_name_orig = f"toxic_{idx:04d}.wav"
            save_audio(wav_orig, sr, os.path.join(OUTPUT_DIR, "audio", file_name_orig))
            
            # 出力音声（Cleaned）を合成
            wav_clean, sr = synthesize_text(runtime, cleaned_text, seed=SEED + idx + 1000)
            file_name_clean = f"clean_{idx:04d}.wav"
            save_audio(wav_clean, sr, os.path.join(OUTPUT_DIR, "audio", file_name_clean))
            
            # レコード追加
            dataset_records.append({
                "id": f"toxic_{idx:04d}",
                "source_type": "toxic_to_clean",
                "input_text": original_text,
                "input_audio": file_name_orig,
                "target_text": cleaned_text,
                "target_audio": file_name_clean,
            })
            
    except FileNotFoundError:
        print("  Warning: toxic_clean_pairs_0.json not found.")

    # 2. clean_sentences_0.json の処理
    #    ペア: (clean_sentence, clean_sentence)
    #    目的: 自己再構成（Identity）または、同じ内容の異なる声色/タイミングの学習用
    print("\n[Process] Processing clean_sentences_0.json...")
    try:
        with open(os.path.join(JSON_DIR, "clean_sentences_0.json"), "r", encoding="utf-8") as f:
            clean_data = json.load(f)
        
        for idx, item in enumerate(clean_data):
            text = item.get("clean_sentence", "")
            topic = item.get("topic", "")
            
            if not text:
                continue
                
            print(f"  Synthesizing identity pair {idx+1}: '{text}'")
            
            # 入力音声と出力音声は同じテキストから生成
            # ※ 厳密な Identity 学習なら同じシードを使うが、
            #    多様性を求めるならシードを変える。ここでは同じシードで同一性を保つ。
            wav_in, sr = synthesize_text(runtime, text, seed=SEED + idx)
            file_name_in = f"clean_id_{idx:04d}_in.wav"
            save_audio(wav_in, sr, os.path.join(OUTPUT_DIR, "audio", file_name_in))
            
            # 出力も同じ（またはわずかに異なるパラメータで再生成）
            wav_out, sr = synthesize_text(runtime, text, seed=SEED + idx) 
            file_name_out = f"clean_id_{idx:04d}_out.wav"
            save_audio(wav_out, sr, os.path.join(OUTPUT_DIR, "audio", file_name_out))
            
            dataset_records.append({
                "id": f"clean_id_{idx:04d}",
                "source_type": "identity",
                "topic": topic,
                "input_text": text,
                "input_audio": file_name_in,
                "target_text": text,
                "target_audio": file_name_out,
            })
            
    except FileNotFoundError:
        print("  Warning: clean_sentences_0.json not found.")

    # 3. データセットメタデータの保存
    print("\n[Save] Saving dataset metadata...")
    meta_path = os.path.join(OUTPUT_DIR, "dataset_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(dataset_records, f, ensure_ascii=False, indent=2)
    
    print(f"[Done] Dataset created in '{OUTPUT_DIR}'")
    print(f"       Audio files: {os.path.join(OUTPUT_DIR, 'audio')}")
    print(f"       Metadata:    {meta_path}")

def save_audio(waveform, sample_rate, filepath):
    """
    波形データをWAVファイルとして保存する。
    scipy.io.wavfile を使用するのが一般的だが、
    依存関係を最小限にするため、標準ライブラリのみで簡易保存する場合もある。
    ここでは scipy を推奨するが、インストールされていない場合は wave モジュールで簡易対応。
    """
    try:
        import scipy.io.wavfile as wavfile
        # float32 [-1, 1] -> int16 [-32768, 32767]
        int16_waveform = np.clip(waveform * 32767, -32768, 32767).astype(np.int16)
        wavfile.write(filepath, sample_rate, int16_waveform)
    except ImportError:
        # scipy がインストールされていない場合のフォールバック（簡易版）
        import wave
        import struct
        
        with wave.open(filepath, 'w') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2) # 16-bit
            wf.setframerate(sample_rate)
            
            # float32 -> int16
            int16_waveform = np.clip(waveform * 32767, -32768, 32767).astype(np.int16)
            wf.writeframes(int16_waveform.tobytes())

if __name__ == "__main__":
    main()
