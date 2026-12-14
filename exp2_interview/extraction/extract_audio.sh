#!/bin/bash
# 音频统一提取：视频音轨 + 独立音频，统一转 16kHz 单声道 WAV
# 需要 sudo 运行（写入 vfat 数据盘）
set -u
SRC=${RAW_VIDEOS:-/mnt/disk3/compressed_videos_raw}
DST=${DECEPTION_WORK:-/mnt/disk3/deception_work}/audio16k
LOG=${DECEPTION_WORK:-/mnt/disk3/deception_work}/logs
cd "$SRC"

# 1) 全部 AVI 的音轨（-all 视频含语音）
find . -type d -name '*-PNG' -prune -o -type f -iname '*.avi' -print | while read -r f; do
    rel="${f#./}"; out="$DST/video_tracks/${rel%.avi}.wav"
    [ -f "$out" ] && continue
    mkdir -p "$(dirname "$out")"
    ffmpeg -nostdin -v error -y -i "$f" -vn -ac 1 -ar 16000 "$out" 2>>$LOG/audio_extract.err || echo "FAIL_VIDEO: $f" >> $LOG/audio_fail.log
done

# 2) 独立音频文件（WAV/m4a），统一重采样
find . -type d -name '*-PNG' -prune -o -type f \( -iname '*.wav' -o -iname '*.m4a' \) -print | while read -r f; do
    rel="${f#./}"; out="$DST/standalone/${rel%.*}.wav"
    [ -f "$out" ] && continue
    mkdir -p "$(dirname "$out")"
    ffmpeg -nostdin -v error -y -i "$f" -ac 1 -ar 16000 "$out" 2>>$LOG/audio_extract.err || echo "FAIL_AUDIO: $f" >> $LOG/audio_fail.log
done

echo "AUDIO_EXTRACT_DONE video_tracks=$(find $DST/video_tracks -name '*.wav' | wc -l) standalone=$(find $DST/standalone -name '*.wav' | wc -l)"
