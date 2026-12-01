# Third-party notices

Movie Review Studio V3 incorporates scripts from Video Recap Skills, copyright (c) 2026 PiteChen, under the MIT License. The included scripts are pinned to commit `41597bf23c4b0782286705ad2726a690406d7165`. See [the upstream repository](https://github.com/zenstory-ai/video-recap-skills/tree/41597bf23c4b0782286705ad2726a690406d7165) and the [complete MIT license and notice](movie_review_studio/recap_upstream/LICENSE).

The vendored scripts have package-relative imports and use the desktop application's bundled media paths, process cancellation, and Windows process flags. V3.1 also enforces the declared frame rate after composing the upstream timeline. The toolkit's physical timeline validator and quality report complement Movie Review Studio's renderer.

The portable ZIP includes the FFmpeg/x264 license and corresponding source in `FFmpeg-Source`. Python package notices are present under `_internal`. eSpeak NG and Whisper are optional separately installed tools. Their voices, models, and service terms are separate from the Video Recap Skills MIT license.

The multi-part narration package also includes LAME 3.100 for MP3 encoding. LAME's corresponding source archive and LGPL notice are in `FFmpeg-Source`, alongside the pinned build script.

The VFR normalization build includes NVIDIA Video Codec interface headers. The pinned header source and license are in `FFmpeg-Source/nv-codec-headers.zip`. Encoding uses the installed NVIDIA driver when available.

The UNSPOKEN film information overlay bundles Cormorant Garamond and Inter under the SIL Open Font License 1.1. The complete notices are included with the fonts in `movie_review_studio/assets/fonts`.

Narration timing uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and its
[base.en model conversion](https://huggingface.co/Systran/faster-whisper-base.en),
derived from [OpenAI Whisper](https://github.com/openai/whisper) under the MIT License.
