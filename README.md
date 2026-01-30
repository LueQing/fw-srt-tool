# fw-srt-tool

## requirements
- Python 3.6+
- ffmpeg
- CUDA Toolkit v12.x

Generate .srt subtitles using faster-whisper.

## Install
pip install fw-srt-tool

## Usage
fw-srt input.mp4
fw-srt input.mp4 -o out.srt
fw-srt input.mp4 --device cpu --compute-type int8
