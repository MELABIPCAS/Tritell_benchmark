#!/bin/bash
# unified audio extraction: video audio tracks + standalone audio, all converted to 16kHz mono WAV
# needs sudo (writes to the vfat data disk)
set -u
SRC=${RAW_VIDEOS:-/mnt/disk3/compressed_videos_raw}
DST=${DECEPTION_WORK:-/mnt/disk3/deception_work}/audio16k
LOG=${DECEPTION_WORK:-/mnt/disk3/deception_work}/logs
cd "$SRC"

# 1) Audio tracks of all AVIs (-all videos contain speech)
find . -type d -name '*-PNG' -prune -o -type f -iname '*.avi' -print | while read -r f; do
    rel="${f#./}"; out="$DST/video_tracks/${rel%.avi}.wav"
    [ -f "$out" ] && continue
    mkdir -p "$(dirname "$out")"
    ffmpeg -nostdin -v error -y -i "$f" -vn -ac 1 -ar 16000 "$out" 2>>$LOG/audio_extract.err || echo "FAIL_VIDEO: $f" >> $LOG/audio_fail.log
done

# 2) Standalone audio files (WAV/m4a), uniformly resampled
find . -type d -name '*-PNG' -prune -o -type f \( -iname '*.wav' -o -iname '*.m4a' \) -print | while read -r f; do
    rel="${f#./}"; out="$DST/standalone/${rel%.*}.wav"
    [ -f "$out" ] && continue
    mkdir -p "$(dirname "$out")"
    ffmpeg -nostdin -v error -y -i "$f" -ac 1 -ar 16000 "$out" 2>>$LOG/audio_extract.err || echo "FAIL_AUDIO: $f" >> $LOG/audio_fail.log
done

echo "AUDIO_EXTRACT_DONE video_tracks=$(find $DST/video_tracks -name '*.wav' | wc -l) standalone=$(find $DST/standalone -name '*.wav' | wc -l)"
