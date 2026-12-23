# MP3 編碼器

`encoder.js`（原檔名 `WasmMediaEncoder.min.js`）和 `mp3.wasm` 來自 npm 套件 `wasm-media-encoders` 0.7.0，未修改：
https://github.com/arseneyr/wasm-media-encoders （MIT，全文在下面）

`mp3.wasm` 是 LAME（https://lame.sourceforge.io ）編譯成的 WebAssembly，LAME 採用 GNU LGPL 授權：
https://www.gnu.org/licenses/old-licenses/lgpl-2.0.html
LAME 的原始碼：https://sourceforge.net/projects/lame/files/lame/ ；編譯方法在上面的 wasm-media-encoders 專案。
它是獨立的檔案，可以換成自己編譯的版本。

MIT License

Copyright (c) 2020-2024 arseneyr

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
