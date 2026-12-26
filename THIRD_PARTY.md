# Third-party material

## DistillDetect

The rule that takes the two largest gains and the threshold fit in `toolmarks/detectors/rawat.py` and `toolmarks/detectors/threshold.py` follow https://github.com/RajatRawat-creator/DistillDetect, under this license:

```
MIT License

Copyright (c) 2026 Rajat Rawat

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Used but not included

- **tau3-bench runs.** `toolmarks.runs` downloads them from the public leaderboard. We found no license for the run files, so do not publish them or the converted copies.
- **ATLAS** (https://github.com/komseok0109/ATLAS). The authors' repository has no license. `toolmarks/detectors/atlas.py` calls a copy that you clone yourself.
- **Model weights.** Each model has its own license on the Hugging Face Hub.
